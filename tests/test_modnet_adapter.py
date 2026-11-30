"""Check MODNet integration with synthetic images and local toy weights."""

from dataclasses import replace

import numpy as np
import pytest

from face_processing_benchmark.core.interfaces import PersonSegmenter
from face_processing_benchmark.core.types import PersonSegmentationResult
from face_processing_benchmark.methods.segmentation.deep_learning import modnet


@pytest.fixture
def config(tmp_path):
    return modnet.MODNetConfig(
        source_path=tmp_path,
        weights_path=tmp_path / "test.ckpt",
        weights_sha256=None,
        device="cpu",
        reference_size=64,
        resize_strategy="official",
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        output_dir=tmp_path,
    )


@pytest.fixture
def mock_model(monkeypatch):
    torch = pytest.importorskip("torch")

    class ToyMODNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.opacity = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, inputs, inference):
            assert inference and not self.training
            assert torch.is_inference_mode_enabled()
            assert inputs.device.type == self.opacity.device.type == "cpu"
            assert tuple(inputs.shape) == (1, 3, 32, 64)
            assert torch.all(inputs[:, 1] == -1)
            assert torch.all(inputs[:, 2] == 1)
            return None, None, inputs[:, :1] * 0.25 + self.opacity

    calls = []

    def build(source_path):
        calls.append(source_path)
        return ToyMODNet()

    monkeypatch.setattr(modnet, "build_official_model", build)
    return torch, calls


def test_cpu_continuous_alpha_at_original_resolution(config, mock_model):
    torch, calls = mock_model
    torch.save({"module.opacity": torch.tensor(0.5)}, config.weights_path)
    segmenter: PersonSegmenter = modnet.MODNetSegmenter(config)
    image = np.zeros((45, 71, 3), dtype=np.uint8)
    image[..., 2] = 255
    image[:, 36:, 0] = 255

    result = segmenter.segment(image)
    repeat = segmenter.segment(image)

    assert isinstance(result, PersonSegmentationResult)
    assert result.status == "ok", result.error_reason
    assert result.internal_size_wh == (64, 32)
    assert result.mask.shape == image.shape[:2]
    assert result.mask.dtype == np.float32
    assert np.isfinite(result.mask).all()
    assert np.all((0 <= result.mask) & (result.mask <= 1))
    np.testing.assert_allclose(result.mask[:, 0], 0.25)
    np.testing.assert_allclose(result.mask[:, -1], 0.75)
    np.testing.assert_array_equal(repeat.mask, result.mask)
    assert calls == [config.source_path]
    assert all(getattr(result, field) >= 0 for field in (
        "preprocess_ms", "inference_ms", "postprocess_ms",
    ))


def test_resize_strategies(config):
    assert config.size_hw(45, 71) == (32, 64)
    assert config.size_hw(36, 54) == (64, 96)
    assert config.size_hw(200, 100) == (128, 64)
    assert config.size_hw(1, 400) == (32, 384)
    assert replace(config, resize_strategy="long_side").size_hw(200, 100) == (64, 32)


def test_missing_weights(config):
    with pytest.raises(FileNotFoundError, match="weights not found"):
        modnet.MODNetSegmenter(config)


def test_invalid_weights(config, mock_model):
    config.weights_path.write_bytes(b"invalid checkpoint")
    with pytest.raises(ValueError, match="Invalid MODNet weights"):
        modnet.MODNetSegmenter(config)


def test_wrong_checksum(config, mock_model):
    config.weights_path.write_bytes(b"invalid checkpoint")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        modnet.MODNetSegmenter(replace(config, weights_sha256="0" * 64))


def test_auto_falls_back_when_cuda_convolution_fails(config, mock_model, monkeypatch):
    torch, _ = mock_model
    torch.save({"opacity": torch.tensor(0.5)}, config.weights_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch, "ones", lambda *shape, **kwargs: torch.empty(*shape, device="cpu")
    )

    def fail(*args):
        raise RuntimeError("No compatible CUDA convolution kernel")

    monkeypatch.setattr(torch.nn.functional, "conv2d", fail)

    segmenter = modnet.MODNetSegmenter(replace(config, device="auto"))
    assert segmenter.device.type == "cpu"
    assert "No compatible CUDA convolution kernel" in segmenter.cuda_fallback_reason
    with pytest.raises(RuntimeError, match="CUDA was requested for MODNet"):
        modnet.MODNetSegmenter(replace(config, device="cuda"))


def test_incompatible_state_dict(config, mock_model):
    torch, _ = mock_model
    torch.save({"unexpected": torch.tensor(1.0)}, config.weights_path)
    with pytest.raises(ValueError, match="Incompatible MODNet weights"):
        modnet.MODNetSegmenter(config)


def test_source_supports_relative_imports(config):
    models = config.source_path / "src/models"
    models.mkdir(parents=True)
    (models / "backbone.py").write_text("WIDTH = 32\n", encoding="utf-8")
    (models / "modnet.py").write_text(
        "from .backbone import WIDTH\n"
        "def MODNet(*, backbone_pretrained):\n"
        "    assert not backbone_pretrained\n"
        "    return WIDTH\n",
        encoding="utf-8",
    )
    assert modnet.build_official_model(config.source_path) == 32
