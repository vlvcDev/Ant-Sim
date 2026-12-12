"""Minimal Buffer GraphQL and single-request tus upload client."""
from base64 import b64encode
from datetime import timedelta
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

API = "https://api.buffer.com"
UPLOAD = "https://uploads.buffer.com/uploads"
MAX_UPLOAD = 100 * 1024 * 1024


class BufferError(RuntimeError):
    pass


class Rejected(BufferError):
    """Buffer explicitly returned a mutation error rather than a post."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def iso_utc(dt):
    from datetime import timezone
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00","Z")


class Buffer:
    def __init__(self, token, *, send=None, sleep=time.sleep):
        if not token:
            raise BufferError("Set BUFFER_API_KEY first. Dry runs do not need credentials.")
        self.token = token
        self.send = send or build_opener(NoRedirect()).open
        self.sleep = sleep

    def _request(self, url, body, headers, timeout=30):
        request = Request(url, data=body, headers={
            **headers, "Authorization": f"Bearer {self.token}", "Accept": "application/json",
        }, method="POST")
        try:
            with self.send(request, timeout=timeout) as r:
                return json.load(r)
        except HTTPError as e:
            if e.code == 429:
                raise BufferError("Buffer rate-limited the request (429); check Buffer before retrying.") from None
            raise BufferError(f"Buffer returned HTTP {e.code}; check the key and account permissions.") from None
        except (OSError, URLError, ValueError) as e:
            raise BufferError(f"Buffer response could not be confirmed ({type(e).__name__}).") from None

    def gql(self, query, **variables):
        result = self._request(API, json.dumps({"query": query, "variables": variables}).encode(),
                               {"Content-Type": "application/json"})
        if not isinstance(result, dict):
            raise BufferError("Invalid Buffer GraphQL response.")
        if result.get("errors") or not isinstance(result.get("data"), dict):
            raise BufferError("Buffer reported a GraphQL error; check key scopes or the current API schema.")
        return result["data"]

    def organizations(self):
        return self.gql("query { account { organizations { id name } } }")["account"]["organizations"]

    def channels(self, org_id):
        return self.gql("""query Channels($input: ChannelsInput!) {
          channels(input: $input) { id name service type isDisconnected isLocked isQueuePaused }
        }""", input={"organizationId": org_id})["channels"]

    def occupied_slots(self, org_id, channel_ids, due):
        found = {}
        cursor = None
        # Exact posting window, including an existing manual post a few minutes either side.
        filters = {"channelIds": channel_ids,
                   "status": ["scheduled", "sending", "sent", "needs_approval"],
                   "dueAt": {"start": iso_utc(due-timedelta(minutes=10)),
                             "end": iso_utc(due+timedelta(minutes=10))}}
        for _ in range(20):
            page = self.gql("""query Slots($input: PostsInput!, $after: String) {
              posts(first: 50, after: $after, input: $input) {
                edges { node { id channelId status dueAt } }
                pageInfo { hasNextPage endCursor }
              }
            }""", input={"organizationId": org_id, "filter": filters}, after=cursor)["posts"]
            for edge in page["edges"]:
                post = edge["node"]
                found[post["channelId"]] = post["id"]
            if not page["pageInfo"]["hasNextPage"]:
                return found
            cursor = page["pageInfo"]["endCursor"]
            if not cursor:
                break
        raise BufferError("Buffer queue pagination was incomplete; no new posts were created.")

    def upload(self, path, org_id):
        def meta(value):
            return b64encode(value.encode()).decode("ascii")
        with path.open("rb") as handle:
            size = path.stat().st_size
            if not 0 < size <= MAX_UPLOAD:
                raise BufferError("The MP4 must be under 100 MiB for this uploader.")
            asset = self._request(UPLOAD, handle, {
                "Tus-Resumable": "1.0.0", "Content-Type": "application/offset+octet-stream",
                "Content-Length": str(size), "Upload-Length": str(size),
                "Upload-Metadata": f"filename {meta(path.name)},organizationId {meta(org_id)}",
            }, timeout=120)
        if not isinstance(asset, dict) or not asset.get("id"):
            raise BufferError("Buffer did not return an uploaded asset ID.")
        return asset

    def wait_for_video(self, org_id, asset):
        asset_id = asset["id"]
        for delay in (5, 10, 20, 40, 60, None):
            if asset.get("status") == "ready" and asset.get("type") == "video":
                return asset_id
            if asset.get("status") not in ("processing", "unknown") or delay is None:
                break
            self.sleep(delay)
            edges = self.gql("""query AssetStatus($input: AssetsInput!) {
              assets(input: $input) { edges { node { id status type } } }
            }""", input={"organizationId": org_id, "ids": [asset_id]})["assets"]["edges"]
            asset = next((e["node"] for e in edges if e["node"]["id"] == asset_id), {})
        raise BufferError("Buffer did not confirm the video is ready; nothing was queued from it.")

    def create_post(self, payload):
        result = self.gql("""mutation Publish($input: CreatePostInput!) {
          createPost(input: $input) {
            __typename
            ... on PostActionSuccess { post { id status dueAt channelId } }
            ... on MutationError { message }
          }
        }""", input=payload)["createPost"]
        if result.get("__typename") == "PostActionSuccess" and result.get("post", {}).get("id"):
            return result["post"]
        if result.get("message"):
            detail = str(result["message"]).replace(self.token, "[redacted]")
            raise Rejected(f"Buffer declined the post: {' '.join(detail.split())[:280]}")
        raise BufferError("Buffer did not confirm a post ID.")
