"""Offline checks for the response validators used by the model-backed tests."""

import struct
import unittest

import service_test_utils as wire


class ServiceProtocolTest(unittest.TestCase):
    def test_health_identifies_the_engine(self):
        self.assertTrue(wire.health_ok({"status": "ok", "engine": "omni"}, "omni"))
        self.assertFalse(wire.health_ok({"status": "ok", "engine": "omni"}, "voxcpm2"))
        self.assertFalse(wire.health_ok({"status": "loading", "engine": "omni"}, "omni"))

    def test_incremental_header_with_odd_length_metadata(self):
        fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 24000, 48000, 2, 16)
        metadata = struct.pack("<4sI", b"JUNK", 1) + b"x\0"
        header = b"RIFF\xff\xff\xff\xffWAVE" + metadata + fmt + b"data\xff\xff\xff\xff"
        for end in range(len(header)):
            self.assertIsNone(wire.wav_stream_header(header[:end]))
        self.assertTrue(wire.valid_stream_header(header, 24000))
        self.assertFalse(wire.valid_stream_header(header, 16000))

    def test_invalid_wire_data(self):
        with self.assertRaises(ValueError):
            wire.wav_stream_header(b"RIFF\0\0\0\0WAVEdata\0\0\0\0")
        for payload in (b"", b"x"):
            with self.assertRaises(ValueError):
                wire.pcm16_samples(payload)


if __name__ == "__main__":
    unittest.main()
