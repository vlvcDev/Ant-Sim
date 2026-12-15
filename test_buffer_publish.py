import base64
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from buffer_api import API, UPLOAD, Buffer, BufferError, Rejected
from buffer_publish import (MT, PublishError, choose_slot, main, payload,
                            publish, render_candidates, target_channels)


class BufferApiTests(unittest.TestCase):
    def test_one_tus_request_for_the_whole_video(self):
        def send(req, **kwargs):
            self.assertEqual(req.full_url, UPLOAD)
            self.assertEqual(req.get_method(), "POST")
            headers = {k.lower(): v for k,v in req.header_items()}
            self.assertEqual(headers["tus-resumable"], "1.0.0")
            self.assertEqual(headers["authorization"], "Bearer key-for-test")
            self.assertEqual(headers["upload-length"], "4")
            self.assertEqual(req.data.read(), b"fake")
            meta = dict(s.split(" ",1) for s in headers["upload-metadata"].split(","))
            self.assertEqual(base64.b64decode(meta["organizationId"]), b"org")
            return io.BytesIO(b'{"id":"asset","status":"ready","type":"video"}')
        with TemporaryDirectory() as d:
            f = Path(d)/"clip.mp4"
            f.write_bytes(b"fake")
            api = Buffer("key-for-test", send=send)
            self.assertEqual(api.wait_for_video("org",api.upload(f,"org")), "asset")

    def test_processing_asset_polls_in_the_same_organization(self):
        def send(req, **kwargs):
            self.assertEqual(req.full_url, API)
            body = json.loads(req.data)
            self.assertEqual(body["variables"]["input"], {"organizationId":"org","ids":["video"]})
            data = {"data":{"assets":{"edges":[{"node":{"id":"video","status":"ready","type":"video"}}]}}}
            return io.BytesIO(json.dumps(data).encode())
        with patch("time.sleep") as unused:
            api = Buffer("test", send=send, sleep=unused)
            self.assertEqual(api.wait_for_video("org",{"id":"video","status":"processing"}), "video")
            unused.assert_called_once_with(5)

    def test_queue_lookup_filters_by_platform_and_due_time(self):
        def send(req, **kwargs):
            body = json.loads(req.data)["variables"]["input"]
            self.assertEqual(body["organizationId"], "org")
            self.assertEqual(body["filter"]["channelIds"],["yt","ig"])
            self.assertEqual(body["filter"]["dueAt"],{
                "start":"2026-07-01T17:50:00.000Z", "end":"2026-07-01T18:10:00.000Z"})
            data = {"data":{"posts":{"edges":[{"node":{"id":"manual","channelId":"ig"}}],
                                        "pageInfo":{"hasNextPage":False,"endCursor":None}}}}
            return io.BytesIO(json.dumps(data).encode())
        api = Buffer("test", send=send)
        self.assertEqual(api.occupied_slots("org",["yt","ig"],datetime(2026,7,1,12,tzinfo=MT)),
                         {"ig":"manual"})


class SchedulingTests(unittest.TestCase):
    def test_mountain_slots_respect_dst_and_reject_stale_runs(self):
        for month,hour in ((1,19),(7,18)):
            s = choose_slot(datetime(2026,month,6,10,45,tzinfo=MT),"auto",live=True)
            self.assertEqual(s[0],"noon")
            self.assertEqual(s[1].astimezone(timezone.utc).hour,hour)
        self.assertEqual(choose_slot(datetime(2026,7,6,17,45,tzinfo=MT),"auto",
                                     live=True)[1].hour,19)
        self.assertIsNone(choose_slot(datetime(2026,7,6,11,45,tzinfo=MT),"auto",live=True))
        self.assertIsNone(choose_slot(datetime(2026,7,6,19,5,tzinfo=MT),"evening",live=True))

    def test_noon_evening_and_next_day_choose_distinct_seeds(self):
        today = datetime(2026,7,1).date()
        tomorrow = datetime(2026,7,2).date()
        seeds = {seed for day in (today,tomorrow) for slot in ("noon","evening")
                 for seed,_ in render_candidates(day,slot)}
        self.assertEqual(len(seeds),20)

    def test_dry_plan_and_queue_guard_need_no_credentials(self):
        with TemporaryDirectory() as d, patch("buffer_publish.Buffer") as client:
            self.assertEqual(main(["--state",d,"daily","--slot","noon","--plan-only"],{}),0)
            self.assertEqual(main(["--state",d,"daily","--mode","queue"],{}),1)
            client.assert_not_called()

    def test_draft_and_queue_payloads_are_platform_specific(self):
        due = datetime(2026,7,1,12,tzinfo=MT)
        draft = payload("instagram","ig","video","title","caption","draft",due)
        self.assertEqual(draft["metadata"]["instagram"]["type"],"reel")
        self.assertTrue(draft["saveToDraft"])
        self.assertNotIn("dueAt",draft)
        live = payload("youtube","yt","video","title","caption","queue",due)
        self.assertEqual(live["metadata"]["youtube"]["type"],"short")
        self.assertEqual(live["metadata"]["youtube"]["categoryId"],"20")
        self.assertEqual(live["schedulingType"],"automatic")
        self.assertEqual(live["mode"],"customScheduled")
        self.assertEqual(live["dueAt"],"2026-07-01T18:00:00.000Z")

    def test_checks_ids_types_and_queue_before_touching_video(self):
        api = unittest.mock.Mock()
        base = {"isDisconnected":False,"isLocked":False,"isQueuePaused":False}
        api.channels.return_value = [dict(base,id="y",service="youtube",type="channel"),
                                     dict(base,id="i",service="instagram",type="profile")]
        with self.assertRaises(PublishError):
            target_channels(api,"org",{"youtube":"y","instagram":"i"},live=True)
        api.channels.return_value[1]["type"] = "business"
        ok = target_channels(api,"org",{"youtube":"y","instagram":"i"},live=True)
        self.assertEqual(set(ok),{"youtube","instagram"})
        with self.assertRaises(PublishError):
            target_channels(api,"org",{"youtube":"i","instagram":"y"},live=True)
        api.upload.assert_not_called()


class RetryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.state = Path(folder.name)
        self.path = self.state/"match.mp4"
        self.path.write_bytes(b"example video")
        self.api = unittest.mock.Mock()
        self.api.upload.return_value = {"id":"asset","status":"ready","type":"video"}
        self.api.wait_for_video.return_value = "asset"
        self.api.occupied_slots.return_value = {}
        self.due = datetime(2026,7,1,12,tzinfo=MT)
        self.channels = {"youtube":{"id":"yt"},"instagram":{"id":"ig"}}
        for fixture in (patch("buffer_publish.now_mt",return_value=datetime(2026,7,1,11,tzinfo=MT)),
                        patch("buffer_publish.validate_video",return_value=51)):
            fixture.start()
            self.addCleanup(fixture.stop)

    def run_job(self,mode="queue"):
        publish(self.api,"org",self.channels,self.path,mode=mode,due=self.due,
                title="Title",caption="Caption",state=self.state)

    def post(self,channel,status="scheduled"):
        return {"channelId":channel,"id":f"post-{channel}","status":status,
                "dueAt":"2026-07-01T18:00:00.000Z"}

    def test_rejected_second_platform_reuses_the_asset_and_does_not_duplicate_first(self):
        self.api.create_post.side_effect = [self.post("yt"),Rejected("not created"),self.post("ig")]
        with self.assertRaises(Rejected):
            self.run_job()
        self.run_job()
        self.run_job()
        self.api.upload.assert_called_once()
        self.assertEqual([p.args[0]["channelId"] for p in self.api.create_post.call_args_list],
                         ["yt","ig","ig"])

    def test_ambiguous_create_leaves_a_pending_receipt_and_stops(self):
        self.api.create_post.side_effect = BufferError("timeout")
        with self.assertRaises(BufferError):
            self.run_job()
        with self.assertRaisesRegex(PublishError,"not confirmed"):
            self.run_job()
        self.api.create_post.assert_called_once()

    def test_existing_posts_skip_upload_entirely(self):
        self.api.occupied_slots.return_value = {"yt":"manual-y","ig":"manual-i"}
        self.run_job()
        self.api.upload.assert_not_called()
        self.api.create_post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
