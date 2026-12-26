#!/usr/bin/env python3

import importlib.util
import pathlib
import sys
import types
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_build_module():
    path = ROOT / "scripts" / "snapdragon" / "build.py"
    sys.path.insert(0, str(path.parent))
    sdk_stub = types.ModuleType("sdk")
    sdk_stub.validate_windows_sdks = lambda: None
    sys.modules.setdefault("sdk", sdk_stub)
    spec = importlib.util.spec_from_file_location("snapdragon_build", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SnapdragonHardeningTest(unittest.TestCase):
    def test_hex_only_arch_list_keeps_v85(self):
        build = load_build_module()
        self.assertIn("v85", build.HEX_ARCH_CHOICES)
        self.assertIn("85", build.HEX_ARCH_CHOICES)
        self.assertEqual(
            build.hex_targets_for_arch(),
            ["ggml-hexagon", "htp-v73", "htp-v75", "htp-v79", "htp-v81", "htp-v85"],
        )
        self.assertEqual(build.hex_targets_for_arch(build.normalize_hex_arch("85")),
                         ["ggml-hexagon", "htp-v85"])

    def test_htp_init_publishes_only_after_resolution(self):
        source = (ROOT / "ggml" / "src" / "ggml-hexagon" / "htp-drv.cpp").read_text()
        init = source[source.index("int htpdrv_init()") : source.index("static int decode_fastrpc_arch_ver")]
        self.assertIn("std::lock_guard<std::mutex> lock(htpdrv_init_mutex);", init)
        self.assertLess(init.index("load_dlsym"), init.index("rpcmem_alloc_pfn        = rpcmem_alloc_local;"))
        self.assertIn("return AEE_EUNABLETOLOAD", init)

    def test_arch_bcd_guard_rejects_invalid_nibbles(self):
        source = (ROOT / "ggml" / "src" / "ggml-hexagon" / "htp-drv.cpp").read_text()
        helper = source[source.index("static int decode_fastrpc_arch_ver") : source.index("int htpdrv_get_arch")]
        self.assertIn("hi > 9u || lo > 9u", helper)
        self.assertIn("decoded >= 68 && decoded <= 99", helper)
        self.assertIn("return AEE_EBADPARM", source[source.index("int htpdrv_get_arch") :])

    def test_server_guard_is_present(self):
        source = (ROOT / "tools" / "server" / "server-android.cpp").read_text()
        self.assertIn("is_gsq_rco_q3k_model", source)
        self.assertIn("is_hexagon_v81", source)
        self.assertIn('gsq_v81 ? "0" : "3"', source)


if __name__ == "__main__":
    unittest.main()
