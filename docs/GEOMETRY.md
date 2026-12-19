# Point clouds and surface normals

![synthetic example](assets/normals_synthetic.png)

*Synthetic depth (a tilted floor and a sphere), not model output: it shows what the normals step does, including the
black ring where depth jumps at the sphere's edge and a normal would be meaningless.*

## Commands

```bash
# from a metric model
edepth pointcloud --checkpoint model.pt -i photo.jpg -o scene.ply --hfov 65
edepth normals    --checkpoint model.pt -i photo.jpg -o normals.png --save-npy --hfov 65

# from depth you already have (metres, .npy, same size as the image)
edepth pointcloud -i photo.jpg --depth depth.npy -o scene.ply --fx 1200
```

Open the `.ply` in MeshLab, CloudCompare, Blender or Open3D. Colours come from the image. `--stride 2` (default) keeps
every second pixel; `--max-depth` drops far points (sky, windows).

## Camera intrinsics matter

A depth map becomes 3D only through the camera's focal length. Pass `--fx` (pixels) if you know it, otherwise
`--hfov` (horizontal field of view in degrees, default 60). A wrong field of view stretches the scene in depth: it
does not break the result, it silently distorts it. Phone main cameras are typically 65-80 degrees; EXIF tags give the
35 mm-equivalent focal length from which a field of view can be computed. Principal point is assumed at the image
centre, pixels square.

## Relative models

Relative (disparity) models have no metric scale, so a metric cloud is impossible and the command refuses by
default. `--relative-ok` maps the disparity to a unitless pseudo-depth in `[1, 10]`: useful for looking at a scene in
3D, wrong for measuring anything, and shape is distorted because the unknown shift is not recovered.

## How normals are computed

Normals come from the cross product of central differences of the back-projected 3D points, oriented to face the camera
(a wall facing you has normal `(0, 0, -1)`). They are masked (black / zeros) where a pixel or a neighbour has invalid
depth, on the 1-pixel border, and where depth jumps by more than 10% across a pixel pair. Verified against analytic
planes and a sphere in `tests/test_geometry.py` (plane error under 1 degree, sphere median under 2 degrees).

Normals inherit the noise of the depth map; finite differences amplify it. Predicted depth is smoother than sensor
depth but can be wavy, so expect rougher normals than the synthetic picture above. Not measured on a trained model.

## Python

```python
from edepth.geometry import Intrinsics, depth_to_points, depth_to_normals, write_ply

k = Intrinsics.from_hfov(width, height, 65.0)
points, colors = depth_to_points(depth, k, rgb_uint8, stride=2, max_depth=20.0)
write_ply("scene.ply", points, colors)
normals, valid = depth_to_normals(depth, k)
```

Convention: x right, y down, z forward (OpenCV). Some viewers show the cloud upside down; flip `y` if so.
