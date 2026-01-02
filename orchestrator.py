"""
Saree VTON Orchestrator (PRODUCTION – PHYSICS WIRED v1.2)
=======================================================
Geometry + physics + diffusion (REFINE ONLY).
"""

from typing import Dict
import numpy as np
import cv2
import logging

from src.utils.resize_pad import resize_and_pad
from src.utils.agnostic import generate_agnostic_image

from src.pose.pose_utils import landmark_to_pixel
from src.physics.body_uv import BodyUVBuilder
from src.physics.pleat_generator import PleatGenerator
from src.physics.warp_engine import WarpEngine
from src.physics.pallu_draper import PalluDraper
from src.physics.depth_order import DepthOrderCompositor
from src.physics.saree_canonicalizer import SareeCanonicalizer

from src.conditioning.control_maps import ControlMapBuilder

logger = logging.getLogger("saree_vton.orchestrator")


class SareeVTONOrchestrator:
    """
    Final production Saree VTON orchestrator.
    """

    def __init__(self, cfg: Dict, pose_extractor, segmenter, diffusion):
        self.cfg = cfg
        self.pose_extractor = pose_extractor
        self.segmenter = segmenter
        self.diffusion = diffusion

        # Physics
        self.body_uv = BodyUVBuilder()
        self.pleats = PleatGenerator(cfg["physics"]["pleats"])
        self.warp = WarpEngine()
        self.pallu = PalluDraper(cfg["physics"]["pallu"])
        self.depth = DepthOrderCompositor()

        self.canonicalizer = SareeCanonicalizer(cfg)

        self.control_builder = ControlMapBuilder(
            image_size=(1024, 1024),
            pose_radius=cfg["conditioning"]["pose_radius"]
        )

    # ------------------------------------------------------------------

    def run(
        self,
        person_rgb: np.ndarray,
        saree_rgb: np.ndarray,
        prompt_override=None,
        negative_prompt_override=None
    ) -> np.ndarray:

        logger.info("🎬 Saree VTON started")

        # --------------------------------------------------
        # 1. Resize (canonical space)
        # --------------------------------------------------
        person = resize_and_pad(person_rgb, (1024, 1024))["image"]
        saree = resize_and_pad(saree_rgb, (1024, 1024))["image"]
        H, W = person.shape[:2]

        # --------------------------------------------------
        # 2. Pose + segmentation
        # --------------------------------------------------
        pose_data = self.pose_extractor.process_image(person)
        if not pose_data["visibility_ok"]:
            raise RuntimeError("Pose landmarks unreliable")

        landmarks = pose_data["landmarks"]

        garment_mask = self.segmenter.segment(person, landmarks)

        # --------------------------------------------------
        # 3. Agnostic mannequin
        # --------------------------------------------------
        agnostic = generate_agnostic_image(
            person,
            garment_mask,
            landmarks
        )

        # --------------------------------------------------
        # 4. Body UV (physics anchors)
        # --------------------------------------------------
        body_uv = self.body_uv.build(landmarks, H, W)
        waist_y = body_uv["waist_center"][1]

        # --------------------------------------------------
        # 5. Saree canonicalization + mask (ROBUST)
        # --------------------------------------------------
        canon = self.canonicalizer.process(saree)
        saree_body = canon["tex_body"]

        saree_mask = (
            (saree_body.sum(axis=2) > 0)
        ).astype(np.uint8) * 255

        # --------------------------------------------------
        # 6. Pleats (WAIST ONLY)
        # --------------------------------------------------
        pleated = self.pleats.apply(
            saree_rgb=saree,
            saree_mask=saree_mask,
            waist_y=waist_y
        )

        # --------------------------------------------------
        # 7. Warp (gravity + convergence)
        # --------------------------------------------------
        warped = self.warp.warp_saree(
            pleated["pleated_saree_rgb"],
            pleated["pleated_saree_mask"],
            body_uv
        )

        # --------------------------------------------------
        # 8. Pallu (SHOULDER THROW ONLY)
        # --------------------------------------------------
        pallu = self.pallu.apply(
            warped["warped_saree_rgb"],
            warped["warped_saree_mask"],
            landmarks
        )

        # --------------------------------------------------
        # 9. Depth ordering (BODY-AWARE)
        # --------------------------------------------------
        body_masks = self._build_body_masks(landmarks, H, W)

        composed = self.depth.compose(
            base_person=agnostic,
            saree_rgb=warped["warped_saree_rgb"],
            saree_mask=warped["warped_saree_mask"],
            pallu_rgb=pallu["pallu_saree_rgb"],
            pallu_mask=pallu["pallu_saree_mask"],
            body_masks=body_masks
        )

        # --------------------------------------------------
        # 10. Diffusion (STRICT REFINE)
        # --------------------------------------------------
        control_maps = self.control_builder.build_all(
            coarse_saree_rgb=composed,
            coarse_saree_mask=warped["warped_saree_mask"],
            body_mask=None,
            pose_landmarks=landmarks,
            conditioning_cfg={}
        )

        refined = self.diffusion.run(
            composite_image=composed,
            control_maps=control_maps,
            prompt_override=prompt_override,
            negative_prompt_override=negative_prompt_override
        )

        logger.info("✅ Saree VTON completed")
        return refined

    # ------------------------------------------------------------------

    def _build_body_masks(self, landmarks, h, w):
        """
        Builds TRUE body-part masks for depth ordering.
        """
        masks = {}

        # --------------------------------------------------
        # Legs (below hips)
        # --------------------------------------------------
        lh = landmark_to_pixel(landmarks[23], h, w)
        rh = landmark_to_pixel(landmarks[24], h, w)
        waist_y = int((lh[1] + rh[1]) * 0.5)

        leg_mask = np.zeros((h, w), dtype=np.uint8)
        leg_mask[waist_y:, :] = 255
        masks["legs"] = leg_mask

        # --------------------------------------------------
        # Arms (thick pose lines)
        # --------------------------------------------------
        arm_mask = np.zeros((h, w), dtype=np.uint8)
        for a, b in [(11, 13), (13, 15), (12, 14), (14, 16)]:
            if landmarks[a].visibility > 0.35 and landmarks[b].visibility > 0.35:
                p1 = landmark_to_pixel(landmarks[a], h, w)
                p2 = landmark_to_pixel(landmarks[b], h, w)
                cv2.line(arm_mask, p1, p2, 255, 22)
        masks["arms"] = arm_mask

        # --------------------------------------------------
        # Face (SAFE subset only)
        # --------------------------------------------------
        face_idxs = [0, 1, 2, 3, 4, 5, 6]
        face_pts = [
            landmark_to_pixel(landmarks[i], h, w)
            for i in face_idxs
            if landmarks[i].visibility > 0.5
        ]

        if len(face_pts) >= 3:
            face_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(
                face_mask,
                np.array(face_pts, dtype=np.int32),
                255
            )
            masks["face"] = face_mask

        return masks
