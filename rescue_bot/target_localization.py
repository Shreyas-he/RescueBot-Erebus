"""Phase 5D onboard target localization using GPS pose, runtime camera FOV, and range sensors."""

from dataclasses import dataclass
import math
from typing import Any, Optional, Tuple

from rescue_bot.camera import CameraMetadata
from rescue_bot.config import (
    CAMERA_CUSTOM_OFFSETS_M,
    CAMERA_DEFAULT_OFFSETS_M,
    COGNITIVE_PHYSICAL_SIZE_M,
    VICTIM_PHYSICAL_SIZE_M,
)
from rescue_bot.localization import PoseEstimate
from rescue_bot.perception import VisualDetection, pixel_x_to_camera_bearing_rad
from rescue_bot.sensors import wrap_angle_rad


@dataclass(frozen=True)
class LocalizedTargetEstimate:
    """World-coordinate localization estimate with explicit uncertainty and range diagnostics."""

    camera_name: str
    category: str
    report_code: str
    world_x_m: float
    world_z_m: float
    x_cm: int
    z_cm: int
    distance_to_robot_m: float
    distance_to_camera_m: float
    camera_bearing_rad: float
    world_ray_yaw_rad: float
    inferred_surface_normal_xz: Tuple[float, float]
    position_uncertainty_m: float
    localization_confidence: float
    uncertain: bool
    range_source: str
    fov_used_rad: float
    reason: str


def resolve_camera_mount_offset_m(camera_name: str, profile: str = "default_epuck") -> Tuple[float, float]:
    """Return camera center offset (forward_m, left_m) in robot frame."""
    if profile != "default_epuck" and camera_name in CAMERA_CUSTOM_OFFSETS_M:
        return CAMERA_CUSTOM_OFFSETS_M[camera_name]
    return CAMERA_DEFAULT_OFFSETS_M.get(camera_name, (0.035, 0.0))


class TargetLocalizer:
    """Estimates target world (x, z) coordinates and uncertainty strictly from onboard sensors."""

    def __init__(self, robot_profile: str = "default_epuck") -> None:
        self.robot_profile = robot_profile

    def _query_sensor_range(
        self,
        sensors: Optional[Any],
        robot_bearing_rad: float,
    ) -> Optional[Tuple[float, str]]:
        """Query LiDAR or centered IR range along `robot_bearing_rad` when geometrically aligned."""
        if sensors is None:
            return None

        # 1. LiDAR narrow ray lookup when available (tightened half-width to avoid door-edge bleed)
        if getattr(getattr(sensors, "hal", None), "lidar", None) is not None and hasattr(
            sensors, "read_lidar_sector"
        ):
            r = sensors.read_lidar_sector(
                center_rad=robot_bearing_rad,
                half_width_rad=math.radians(4.5),
                min_valid_m=0.015,
            )
            if r is not None and 0.015 <= r <= 0.45:
                return float(r), "lidar_ray"

        # 2. IR directional corroboration matching actual e-puck mounting angles (NUE CCW +left)
        if hasattr(sensors, "read_distance_sensors"):
            ir_map = sensors.read_distance_sensors()
            if ir_map:
                # Angle (rad, +CCW left) & radial body offset (m) for each e-puck IR sensor
                ir_geom = (
                    (("ps0", "ps7"), 0.0, 0.037, math.radians(18.0), "ir_front"),
                    (("ps6",), math.radians(45.8), 0.035, math.radians(16.0), "ir_front_left"),
                    (("ps1",), math.radians(-44.2), 0.035, math.radians(16.0), "ir_front_right"),
                    (("ps5",), math.pi * 0.5, 0.036, math.radians(16.0), "ir_left"),
                    (("ps2",), -math.pi * 0.5, 0.036, math.radians(16.0), "ir_right"),
                )
                for keys, center_ang, offset_m, tol_rad, src_lbl in ir_geom:
                    if abs(wrap_angle_rad(robot_bearing_rad - center_ang)) <= tol_rad:
                        vals = [ir_map[k] for k in keys if k in ir_map and ir_map[k] < 0.22]
                        if vals:
                            return float(min(vals) + offset_m), src_lbl
        return None

    def _raycast_confirmed_wall(
        self,
        maze_map: Optional[Any],
        cam_world_x: float,
        cam_world_z: float,
        world_ray_yaw: float,
        max_range_m: float = 0.40,
    ) -> Optional[float]:
        """Intersect viewing ray with closest confirmed MazeMap WALL boundary face."""
        if maze_map is None or not hasattr(maze_map, "edges"):
            return None
        rx = -math.sin(world_ray_yaw)
        rz = -math.cos(world_ray_yaw)
        ts = float(getattr(maze_map, "tile_size_m", 0.120))
        ox = float(getattr(maze_map, "origin_x", 0.0))
        oz = float(getattr(maze_map, "origin_z", 0.0))
        half_wall = 0.005
        best_t: Optional[float] = None

        for edge_key, rec in maze_map.edges.items():
            if getattr(getattr(rec, "state", None), "value", str(getattr(rec, "state", ""))) != "wall":
                continue
            (ax, az), (bx, bz) = edge_key
            if ax != bx and az == bz:
                # Vertical wall edge between (min_x, az) and (min_x+1, az)
                if abs(rx) < 1e-5:
                    continue
                edge_center_x = ox + (min(ax, bx) + 0.5) * ts
                face_x = edge_center_x - half_wall if rx > 0.0 else edge_center_x + half_wall
                t = (face_x - cam_world_x) / rx
                if 0.015 <= t <= max_range_m:
                    hz = cam_world_z + t * rz
                    z_center = oz + az * ts
                    if abs(hz - z_center) <= (0.52 * ts):
                        if best_t is None or t < best_t:
                            best_t = t
            elif az != bz and ax == bx:
                # Horizontal wall edge between (ax, min_z) and (ax, min_z+1)
                if abs(rz) < 1e-5:
                    continue
                edge_center_z = oz + (min(az, bz) + 0.5) * ts
                face_z = edge_center_z - half_wall if rz > 0.0 else edge_center_z + half_wall
                t = (face_z - cam_world_z) / rz
                if 0.015 <= t <= max_range_m:
                    hx = cam_world_x + t * rx
                    x_center = ox + ax * ts
                    if abs(hx - x_center) <= (0.52 * ts):
                        if best_t is None or t < best_t:
                            best_t = t
        return best_t

    def localize_detection(
        self,
        detection: VisualDetection,
        camera_meta: CameraMetadata,
        pose: PoseEstimate,
        sensors: Optional[Any] = None,
        maze_map: Optional[Any] = None,
    ) -> LocalizedTargetEstimate:
        """Transform 2D detection + pose + runtime FOV into world coordinates & uncertainty."""
        # Always prioritize runtime camera FOV from CameraMetadata (e.g. 1.000 rad), not static fallback
        fov_rad = float(camera_meta.fov_rad)
        width = max(1, int(camera_meta.width))
        height = max(1, int(camera_meta.height))
        bx, by, bw, bh = detection.bbox_xywh
        cx_px = bx + (bw - 1) * 0.5

        cam_bearing = pixel_x_to_camera_bearing_rad(cx_px, width, fov_rad)
        focal_px = (width * 0.5) / max(1e-6, math.tan(fov_rad * 0.5))

        target_h_m = (
            VICTIM_PHYSICAL_SIZE_M if detection.category == "victim" else COGNITIVE_PHYSICAL_SIZE_M
        )
        apparent_h = max(1.0, float(detection.apparent_height_px))

        # Edge-clipping & severe oblique skew checks (prevent treating clipped size as exact depth)
        touches_border = (bx <= 0) or (by <= 0) or ((bx + bw) >= width) or ((by + bh) >= height)
        aspect = bw / float(max(1, bh))
        severe_oblique = (aspect < 0.52) or (aspect > 1.75)
        tiny_bbox = apparent_h <= 5.0

        # Vertical extent is invariant to vertical-axis wall yaw obliqueness
        depth_cam_m = (target_h_m * focal_px) / apparent_h
        ray_range_m = depth_cam_m / max(0.45, math.cos(cam_bearing))
        ray_range_m = max(0.015, min(0.60, ray_range_m))

        robot_bearing = wrap_angle_rad(camera_meta.yaw_offset_rad + cam_bearing)
        world_ray_yaw = wrap_angle_rad(pose.yaw_rad + robot_bearing)

        fwd_off, left_off = resolve_camera_mount_offset_m(camera_meta.name, self.robot_profile)
        fwd_x = -math.sin(pose.yaw_rad)
        fwd_z = -math.cos(pose.yaw_rad)
        left_x = -math.cos(pose.yaw_rad)
        left_z = math.sin(pose.yaw_rad)

        cam_world_x = pose.x + fwd_x * fwd_off + left_x * left_off
        cam_world_z = pose.z + fwd_z * fwd_off + left_z * left_off

        # Base pinhole range uncertainty scales quadratically with distance & inversely with height_px
        rel_px_err = 1.25 / max(3.0, apparent_h)
        unc_m = max(0.010, ray_range_m * rel_px_err)
        range_source = "pinhole_vertical"
        reason = "nominal_pinhole"

        sensor_hit = self._query_sensor_range(sensors, robot_bearing)
        wall_hit_m = self._raycast_confirmed_wall(maze_map, cam_world_x, cam_world_z, world_ray_yaw)
        final_cam_range_m = ray_range_m
        if sensor_hit is not None:
            s_robot_dist, s_src = sensor_hit
            # Project (fwd_off, left_off) camera mount offset onto viewing ray in robot frame
            cam_proj = fwd_off * math.cos(robot_bearing) + left_off * math.sin(robot_bearing)
            s_cam_dist = max(0.015, s_robot_dist - cam_proj)
            diff = abs(s_cam_dist - ray_range_m)
            disagree_tol = min(0.115, max(0.055, ray_range_m * (2.0 / max(3.5, apparent_h))))
            if diff <= disagree_tol and not touches_border:
                # Agreeing range sensor reduces depth variance cleanly (especially valuable for small 1.6cm victims)
                w_sensor = 0.78 if detection.category == "victim" else 0.65
                final_cam_range_m = w_sensor * s_cam_dist + (1.0 - w_sensor) * ray_range_m
                unc_m = min(unc_m, 0.012 + 0.20 * diff)
                range_source = f"fused({s_src}+pinhole)"
                reason = "sensor_corroborated"
            elif touches_border and s_cam_dist <= 0.25:
                final_cam_range_m = s_cam_dist
                unc_m = max(unc_m, 0.032)
                range_source = f"{s_src}_clipped_fallback"
                reason = "clipped_bbox_sensor_range"
            else:
                unc_m = max(unc_m, min(0.06, 0.45 * diff))
                reason = f"range_disagreement({diff:.3f}m)"
        elif wall_hit_m is not None:
            w_diff = abs(wall_hit_m - ray_range_m)
            if w_diff <= max(0.07, 0.40 * ray_range_m) and not touches_border:
                w_wall = 0.72 if detection.category == "victim" else 0.60
                final_cam_range_m = w_wall * wall_hit_m + (1.0 - w_wall) * ray_range_m
                unc_m = min(unc_m, 0.015 + 0.20 * w_diff)
                range_source = "fused(maze_wall+pinhole)"
                reason = "wall_geometry_corroborated"
            elif touches_border and wall_hit_m <= 0.25:
                final_cam_range_m = wall_hit_m
                unc_m = max(unc_m, 0.030)
                range_source = "maze_wall_clipped_fallback"
                reason = "clipped_bbox_wall_range"

        uncertain = False
        if touches_border and sensor_hit is None and wall_hit_m is None:
            unc_m = max(unc_m, 0.055)
            uncertain = True
            reason = "partial_border_clip_uncertain"
        elif tiny_bbox and sensor_hit is None and wall_hit_m is None:
            unc_m = max(unc_m, 0.050)
            uncertain = True
            reason = "too_few_pixels_uncertain"
        elif severe_oblique:
            unc_m = max(unc_m, 0.040)
            uncertain = True
            reason = "oblique_perspective_uncertain"

        ray_x = -math.sin(world_ray_yaw)
        ray_z = -math.cos(world_ray_yaw)
        world_x = cam_world_x + ray_x * final_cam_range_m
        world_z = cam_world_z + ray_z * final_cam_range_m
        dist_robot = math.hypot(world_x - pose.x, world_z - pose.z)

        # Target's wall surface normal points roughly opposite the viewing ray back toward robot
        surf_nx, surf_nz = -ray_x, -ray_z

        loc_conf = max(0.05, min(1.0, 1.0 - (unc_m / 0.09)))
        if uncertain:
            loc_conf *= 0.65

        return LocalizedTargetEstimate(
            camera_name=camera_meta.name,
            category=detection.category,
            report_code=detection.report_code,
            world_x_m=world_x,
            world_z_m=world_z,
            x_cm=int(round(world_x * 100.0)),
            z_cm=int(round(world_z * 100.0)),
            distance_to_robot_m=dist_robot,
            distance_to_camera_m=final_cam_range_m,
            camera_bearing_rad=cam_bearing,
            world_ray_yaw_rad=world_ray_yaw,
            inferred_surface_normal_xz=(surf_nx, surf_nz),
            position_uncertainty_m=unc_m,
            localization_confidence=loc_conf,
            uncertain=uncertain,
            range_source=range_source,
            fov_used_rad=fov_rad,
            reason=reason,
        )

    def estimate_world_xz(
        self,
        detection: VisualDetection,
        camera_meta: CameraMetadata,
        robot_x_m: float,
        robot_z_m: float,
        robot_yaw_rad: float,
    ) -> Optional[Tuple[float, float]]:
        """TargetLocalizerProtocol implementation returning (world_x_m, world_z_m) if reliable."""
        stub_pose = PoseEstimate(
            x=robot_x_m,
            y=0.0,
            z=robot_z_m,
            yaw_rad=robot_yaw_rad,
            start_x=0.0,
            start_y=0.0,
            start_z=0.0,
            start_yaw_rad=0.0,
            distance_from_start_m=0.0,
            odometry_total_m=0.0,
            heading_source="external",
            teleport_detected=False,
            yaw_drift_corrected=False,
            timestamp_s=detection.timestamp_s,
        )
        est = self.localize_detection(detection, camera_meta, stub_pose, sensors=None)
        if est.uncertain:
            return None
        return est.world_x_m, est.world_z_m
