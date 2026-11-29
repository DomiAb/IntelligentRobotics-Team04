import pytest

from calvin_env.utils.robot_transparency import transparent_robot_visuals


class FakeBulletClient:
    def __init__(self):
        self.colors = {(1, 0): (0.2, 0.3, 0.4, 1.0), (1, 1): (0.5, 0.6, 0.7, 0.8)}

    def getVisualShapeData(self, body_id, physicsClientId):
        return [
            (body_id, link, 0, (), b"", (), (), self.colors[(body_id, link)])
            for shape_body, link in self.colors
            if shape_body == body_id
        ]

    def changeVisualShape(self, body_id, link_index, shapeIndex, rgbaColor, physicsClientId):
        self.colors[(body_id, link_index)] = tuple(rgbaColor)


def test_transparent_robot_visuals_restore_colors_after_normal_render():
    client = FakeBulletClient()
    initial = client.colors.copy()

    with transparent_robot_visuals(client, (1,), physics_client_id=0):
        assert all(color[3] == 0.0 for color in client.colors.values())

    assert client.colors == initial


def test_transparent_robot_visuals_restore_colors_after_render_error():
    client = FakeBulletClient()
    initial = client.colors.copy()

    with pytest.raises(RuntimeError, match="render failed"):
        with transparent_robot_visuals(client, (1,), physics_client_id=0):
            raise RuntimeError("render failed")

    assert client.colors == initial
