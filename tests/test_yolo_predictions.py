import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from vn_tsd.pipelines.yolo.predict import postprocess, predict_batch


def raw_boxes(boxes, classes=None, scores=None):
    raw = torch.zeros(1, 56, len(boxes))
    for index, box in enumerate(boxes):
        raw[0, :4, index] = torch.tensor(box)
        raw[0, 4 + (classes[index] if classes else 0), index] = scores[index] if scores else 0.9
    return raw


@pytest.mark.parametrize("width,height", [(0, 2), (2, 0), (-2, 2), (2, -2)])
def test_invalid_geometry_rejected_before_nms(width, height):
    raw = raw_boxes([[10, 10, width, height], [20, 20, 0.01, 0.01]])
    diagnostics = {}
    result = postprocess(raw, 1, diagnostics=diagnostics)[0]
    assert result.shape == (1, 6)
    assert result[0, 2] > result[0, 0] and result[0, 3] > result[0, 1]
    assert diagnostics["invalid_geometry"] == 1
    assert diagnostics["invalid_geometry_examples"][0]["xywh"][2:] == [width, height]
    assert torch.equal(raw, raw_boxes([[10, 10, width, height], [20, 20, 0.01, 0.01]]))


def test_class_aware_nms_confidence_six_anchors_and_small_high_class():
    # Exactly six anchors exercises the native NMS end-to-end shape ambiguity.
    raw = raw_boxes([[10, 10, 2, 2]] * 3 + [[20, 20, .01, .01], [40, 40, 1, 1], [60, 60, 0, 1]],
                    classes=[0, 0, 1, 51, 0, 0], scores=[.9, .8, .7, .6, .1, .99])
    result = postprocess(raw, 1, conf=.2)[0]
    assert result.shape == (3, 6)
    assert result[:, 5].tolist() == [0, 1, 51]
    assert (result[2, 2:4] > result[2, :2]).all()
    assert len(postprocess(raw, 1, conf=.2, max_det=2)[0]) == 2


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("channel", [0, 4, 55])
def test_nonfinite_fails_even_below_threshold(bad, channel):
    raw = raw_boxes([[10, 10, 2, 2]])
    raw[0, channel, 0] = bad
    with pytest.raises(ValueError, match="Nonfinite"):
        postprocess(raw, 1, conf=.99)


@pytest.mark.parametrize("shape", [(1, 55, 10), (2, 56, 10), (1, 10, 56), (56, 10), (1, 10, 6)])
def test_bad_structure_fails(shape):
    with pytest.raises(ValueError, match="shaped"):
        postprocess(torch.zeros(shape), 1)


def test_empty_batched_and_invalid_probabilities():
    assert [len(rows) for rows in postprocess(torch.zeros(2, 56, 0), 2)] == [0, 0]
    raw = raw_boxes([[10, 10, 2, 2]])
    assert [len(rows) for rows in postprocess(raw.repeat(2, 1, 1), 2)] == [1, 1]
    raw[0, 4, 0] = 1.01
    with pytest.raises(ValueError, match="probabilities"):
        postprocess(raw, 1)


class FixtureModel(torch.nn.Module):
    def __init__(self, raw):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        head = torch.nn.Identity()
        head.nc, head.end2end, head.xyxy, head.cv2 = 52, True, True, torch.nn.Identity()
        self.model = torch.nn.ModuleList([torch.nn.Dropout(), head])
        self.model[0].eval()
        self.raw = raw

    def forward(self, batch):
        assert batch.shape[1:] == (3, 640, 640)
        assert batch.max() <= 1
        assert not self.model[-1].end2end and not self.model[-1].xyxy
        return self.raw, {}


@pytest.mark.parametrize("corrupt", [False, True])
def test_actual_prediction_path_restores_model_flags(corrupt):
    raw = raw_boxes([[10, 10, -2, 2], [30, 30, .01, .01]])
    if corrupt:
        raw[0, 0, 0] = float("nan")
    model = FixtureModel(raw)
    before = [m.training for m in model.modules()]
    images = [Image.new("RGB", (640, 640))]
    if corrupt:
        with pytest.raises(ValueError, match="Nonfinite"):
            predict_batch(model, images)
    else:
        assert len(predict_batch(model, images)[0]) == 1
    assert before == [m.training for m in model.modules()]
    assert model.model[-1].end2end and model.model[-1].xyxy


@pytest.mark.parametrize("label", [-1, 52, 0.5])
def test_corrupted_postprocessing_class_ids_remain_fatal(label, monkeypatch):
    from vn_tsd.pipelines.yolo import predict
    model = FixtureModel(raw_boxes([[10, 10, 2, 2]]))
    monkeypatch.setattr(predict, "postprocess", lambda *a, **kw: [torch.tensor([[1, 1, 2, 2, .9, label]])])
    with pytest.raises(ValueError, match="Invalid model prediction"):
        predict_batch(model, [Image.new("RGB", (640, 640))])
    assert model.training and model.model[-1].end2end


def test_direct_regression_decoder_can_emit_finite_negative_extent():
    pytest.importorskip("ultralytics")
    from ultralytics.nn.modules.head import Detect
    head = Detect(nc=52, reg_max=1, end2end=True, ch=(256, 512, 512))
    head.end2end = False
    decoded = head.decode_bboxes(torch.tensor([[[-1.], [1.], [-1.], [1.]]]),
                                torch.tensor([[[10.], [10.]]]))
    assert isinstance(head.dfl, torch.nn.Identity)
    assert torch.isfinite(decoded).all() and decoded[0, 2, 0] < 0
    raw = torch.cat((decoded, torch.full((1, 52, 1), .5)), 1)
    assert len(postprocess(raw, 1)[0]) == 0
