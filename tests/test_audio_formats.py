"""Every WAV encoding the reader supports, plus the edge cases it must reject."""

import struct

import numpy as np
import pytest

from gemma_wav_transcriber.audio import AudioError, level_dbfs, read_wav, resample, split_chunks

from .test_audio import tone


def wav_bytes(fmt_tag, channels, rate, bits, body, extensible_tag=None, data_size=None):
    """Build a WAV file by hand so any header combination can be tested."""
    block = channels * bits // 8
    if extensible_tag is None:
        fmt = struct.pack("<HHIIHH", fmt_tag, channels, rate, rate * block, block, bits)
    else:
        fmt = struct.pack("<HHIIHH", 0xFFFE, channels, rate, rate * block, block, bits)
        fmt += struct.pack("<HHI", 22, bits, 0) + struct.pack("<H", extensible_tag) + b"\x00" * 14
    size = len(body) if data_size is None else data_size
    riff = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    riff += b"LIST" + struct.pack("<I", 3) + b"abc\x00"  # Odd-sized extra chunk with its pad byte
    riff += b"data" + struct.pack("<I", size) + body
    return b"RIFF" + struct.pack("<I", len(riff)) + riff


SRC = tone(0.25, 8000, amp=0.5)


@pytest.mark.parametrize(
    "bits, encode, atol",
    [
        (8, lambda s: np.round(s * 127 + 128).astype(np.uint8).tobytes(), 2e-2),
        (16, lambda s: (s * 32767).astype("<i2").tobytes(), 1e-4),
        (24, lambda s: b"".join(int(v).to_bytes(3, "little", signed=True) for v in (s * 8388607).astype(np.int32)), 1e-6),
        (32, lambda s: (s * 2147483647).astype("<i4").tobytes(), 1e-6),
    ],
)
def test_integer_pcm(tmp_path, bits, encode, atol):
    p = tmp_path / f"pcm{bits}.wav"
    p.write_bytes(wav_bytes(1, 1, 8000, bits, encode(SRC)))
    samples, rate = read_wav(p)
    assert rate == 8000
    assert np.allclose(samples, SRC, atol=atol)


def test_float64(tmp_path):
    p = tmp_path / "f64.wav"
    p.write_bytes(wav_bytes(3, 1, 8000, 64, SRC.astype("<f8").tobytes()))
    assert np.allclose(read_wav(p)[0], SRC, atol=1e-6)


def test_extensible_header(tmp_path):
    p = tmp_path / "ext.wav"
    p.write_bytes(wav_bytes(None, 1, 8000, 16, (SRC * 32767).astype("<i2").tobytes(), extensible_tag=1))
    assert np.allclose(read_wav(p)[0], SRC, atol=1e-4)


def test_streamed_file_with_wrong_data_size(tmp_path):
    # Recorders that never went back to fix the header write 0xFFFFFFFF or a too-large size.
    p = tmp_path / "stream.wav"
    p.write_bytes(wav_bytes(1, 1, 8000, 16, (SRC * 32767).astype("<i2").tobytes(), data_size=0xFFFFFFFF))
    assert read_wav(p)[0].size == SRC.size


def test_stereo_is_mixed_to_mono(tmp_path):
    left, right = SRC, -SRC * 0.5
    interleaved = np.column_stack([left, right]).ravel()
    p = tmp_path / "stereo.wav"
    p.write_bytes(wav_bytes(3, 2, 8000, 32, interleaved.astype("<f4").tobytes()))
    assert np.allclose(read_wav(p)[0], (left + right) / 2, atol=1e-6)


@pytest.mark.parametrize(
    "data, message",
    [
        (lambda: wav_bytes(1, 1, 8000, 40, b"\x00" * 30), "unsupported PCM bit depth"),
        (lambda: wav_bytes(3, 1, 8000, 16, b"\x00" * 30), "unsupported float bit depth"),
        (lambda: wav_bytes(0x55, 1, 8000, 16, b"\x00" * 30), "unsupported WAV encoding"),
        (lambda: wav_bytes(1, 0, 8000, 16, b"\x00" * 30), "invalid header"),
        (lambda: b"RIFF\x04\x00\x00\x00WAVE", "missing fmt or data chunk"),
    ],
)
def test_bad_files(tmp_path, data, message):
    p = tmp_path / "bad.wav"
    p.write_bytes(data())
    with pytest.raises(AudioError, match=message):
        read_wav(p)


def test_level_dbfs():
    peak, rms = level_dbfs(np.full(100, 0.5, dtype=np.float32))
    assert peak == pytest.approx(-6.02, abs=0.01)
    assert rms == pytest.approx(-6.02, abs=0.01)
    assert level_dbfs(np.zeros(0, dtype=np.float32)) == (float("-inf"), float("-inf"))
    assert level_dbfs(np.zeros(10, dtype=np.float32))[0] == float("-inf")


def test_resample_up_and_same_rate():
    same = tone(1.0, 16000)
    assert resample(same, 16000) is not None and resample(same, 16000).size == 16000
    assert resample(tone(1.0, 8000), 8000).size == 16000
    assert resample(np.zeros(0, dtype=np.float32), 44100).size == 0


def test_short_audio_is_one_chunk_and_taps_are_dropped():
    assert len(split_chunks(tone(5.0, 16000))) == 1
    assert split_chunks(tone(0.2, 16000)) == []
