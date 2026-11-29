from contextlib import contextmanager


@contextmanager
def transparent_robot_visuals(client, body_ids, physics_client_id, alpha=0.0):
    """Temporarily change robot visual alpha without affecting physics or future renders."""
    original_shapes = []
    try:
        for body_id in body_ids:
            if body_id is None:
                continue
            shapes = client.getVisualShapeData(body_id, physicsClientId=physics_client_id) or []
            shape_indices = {}
            for shape in shapes:
                link_index = shape[1]
                shape_index = shape_indices.get(link_index, 0)
                shape_indices[link_index] = shape_index + 1
                rgba = tuple(shape[7])
                original_shapes.append((body_id, link_index, shape_index, rgba))
                client.changeVisualShape(
                    body_id,
                    link_index,
                    shapeIndex=shape_index,
                    rgbaColor=(*rgba[:3], alpha),
                    physicsClientId=physics_client_id,
                )
        yield
    finally:
        for body_id, link_index, shape_index, rgba in reversed(original_shapes):
            client.changeVisualShape(
                body_id,
                link_index,
                shapeIndex=shape_index,
                rgbaColor=rgba,
                physicsClientId=physics_client_id,
            )
