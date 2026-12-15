"""Automatic tier selection keeps explicit diagnostics and portable installs."""
from os import environ
from sys import modules
import unittest
from unittest.mock import patch

import reel_hybrid as hybrid
from reel_hybrid import OreSiege
from reel_siege_accel import SiegeKernels, bridge


@unittest.skipUnless(hybrid.implementation.name == "cpython" and hybrid.version_info[:2] == (3, 12)
                     and hybrid.np.__version__.split(".",1)[0] == "2",
                     "native selection requires CPython 3.12 and NumPy 2")
class AccelerationDefaultTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(environ, {
            k: v for k,v in environ.items() if not k.startswith("ANT_SIM_")
        }, clear=True))
        self.enterContext(patch.object(hybrid, "platform", "linux"))
        self.enterContext(patch.object(hybrid, "machine", return_value="x86_64"))

    @unittest.skipUnless(getattr(bridge,"TICK_API",0) == 1 and getattr(bridge,"STATE_API",0) == 2,
                         "built native bridge")
    def test_installed_bridge_uses_the_entire_stack_without_flags(self):
        race = OreSiege(1820)
        self.assertTrue(race._accelerate)
        self.assertIsNotNone(race._native_state)
        race.step()
        self.assertTrue(race._kernels.native_tick)
        self.assertTrue(race._kernels.indexed_combat)
        self.assertIsNotNone(race._kernels.open_area)

    def test_missing_bridge_uses_numba_only(self):
        with patch("reel_siege_accel.bridge", None):
            race = OreSiege(1820)
            self.assertTrue(race._accelerate)
            self.assertIsNone(race._native_state)
            self.assertFalse(SiegeKernels(race).native_tick)

    def test_missing_accelerator_import_uses_reference(self):
        with patch.dict(modules, {"reel_siege_accel":None}):
            race = OreSiege(1820)
            self.assertFalse(race._accelerate)
            self.assertIsNone(race._native_state)
            race.step()

    def test_arm_and_living_bridge_do_not_enable_automatically(self):
        with patch.object(hybrid,"machine",return_value="aarch64"):
            self.assertFalse(OreSiege(1820)._accelerate)
            with patch.dict(environ, {"ANT_SIM_ACCEL":"1"}):
                self.assertTrue(hybrid._acceleration_enabled(False))
        self.assertFalse(hybrid._acceleration_enabled(True))

    def test_explicit_controls_still_work(self):
        with patch.dict(environ, {"ANT_SIM_ACCEL":"0"}):
            race = OreSiege(1820)
            self.assertFalse(race._accelerate)
            self.assertIsNone(race._native_state)
        with patch.dict(environ, {"ANT_SIM_TICK":"0"}):
            race = OreSiege(1820)
            self.assertTrue(race._accelerate)
            self.assertIsNone(race._native_state)
            self.assertFalse(SiegeKernels(race).native_tick)
        with patch.dict(environ, {"ANT_SIM_STATE":"0"}):
            self.assertIsNone(OreSiege(1820)._native_state)
