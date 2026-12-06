"""Deterministic Smart-Spaces warehouse/factory video fixtures with planted CV anomalies."""

from __future__ import annotations

from visionforge.data.schema import BoundingBox, FrameRecord, VideoQASample, ZonePolygon

WAREHOUSE_ZONES: list[ZonePolygon] = [
    ZonePolygon(
        zone_id="zone_loading_dock",
        name="Restricted Forklift Lane",
        x1=500.0,
        y1=200.0,
        x2=980.0,
        y2=650.0,
        restricted_classes=["person", "person_no_helmet"],
    ),
    ZonePolygon(
        zone_id="zone_assembly",
        name="Assembly Bay A",
        x1=80.0,
        y1=180.0,
        x2=460.0,
        y2=620.0,
        restricted_classes=["forklift"],
    ),
]


def build_demo_video_dataset() -> tuple[list[FrameRecord], list[VideoQASample]]:
    """Build realistic multi-video smart-space frames + Video QA queries + planted anomalies."""
    frames: list[FrameRecord] = [
        # --- Video 1: Warehouse Aisle Cam (person without helmet enters forklift lane at 4s-8s) ---
        FrameRecord(
            frame_id="vid01_f000",
            video_id="warehouse_cam_01",
            scene_id="aisle_north",
            frame_idx=0,
            timestamp_s=0.0,
            dhash_hex="0f0f0f0f0f0f0f01",
            caption="Forklift moving pallets along the restricted forklift lane; worker in bay A.",
            ground_truth_boxes=[
                BoundingBox(x1=560, y1=260, x2=740, y2=480, label="forklift", track_id=1),
                BoundingBox(x1=150, y1=250, x2=240, y2=490, label="person", track_id=2),
            ],
        ),
        FrameRecord(
            frame_id="vid01_f001",
            video_id="warehouse_cam_01",
            scene_id="aisle_north",
            frame_idx=1,
            timestamp_s=2.0,
            dhash_hex="1f1f1f1f1f1f1f02",
            caption="Forklift continues east in aisle; worker without helmet approaches lane edge.",
            ground_truth_boxes=[
                BoundingBox(x1=610, y1=265, x2=790, y2=485, label="forklift", track_id=1),
                BoundingBox(x1=420, y1=260, x2=505, y2=500, label="person_no_helmet", track_id=3),
            ],
        ),
        FrameRecord(
            frame_id="vid01_f002",
            video_id="warehouse_cam_01",
            scene_id="aisle_north",
            frame_idx=2,
            timestamp_s=4.0,
            dhash_hex="2f2f2f2f2f2f2f04",
            caption=(
                "Safety alert: worker without helmet enters restricted forklift lane "
                "near moving forklift."
            ),
            ground_truth_boxes=[
                BoundingBox(x1=650, y1=270, x2=830, y2=490, label="forklift", track_id=1),
                BoundingBox(x1=530, y1=265, x2=615, y2=505, label="person_no_helmet", track_id=3),
            ],
        ),
        FrameRecord(
            frame_id="vid01_f003",
            video_id="warehouse_cam_01",
            scene_id="aisle_north",
            frame_idx=3,
            timestamp_s=6.0,
            dhash_hex="3f3f3f3f3f3f3f08",
            caption=(
                "Worker without helmet walks through center of restricted forklift lane "
                "while forklift slows down."
            ),
            ground_truth_boxes=[
                BoundingBox(x1=670, y1=270, x2=850, y2=490, label="forklift", track_id=1),
                BoundingBox(x1=575, y1=270, x2=660, y2=510, label="person_no_helmet", track_id=3),
            ],
        ),
        FrameRecord(
            frame_id="vid01_f004",
            video_id="warehouse_cam_01",
            scene_id="aisle_north",
            frame_idx=4,
            timestamp_s=8.0,
            dhash_hex="4f4f4f4f4f4f4f10",
            caption="Worker exits forklift lane toward staging area; forklift resumes route.",
            ground_truth_boxes=[
                BoundingBox(x1=710, y1=275, x2=890, y2=495, label="forklift", track_id=1),
                BoundingBox(x1=1020, y1=280, x2=1100, y2=510, label="person_no_helmet", track_id=3),
            ],
        ),
        # --- Video 2: Assembly Bay Cam (forklift enters assembly bay at 4s-6s) ---
        FrameRecord(
            frame_id="vid02_f000",
            video_id="factory_cam_02",
            scene_id="assembly_bay",
            frame_idx=0,
            timestamp_s=0.0,
            dhash_hex="a1a1a1a1a1a1a101",
            caption="Two technicians with helmets inspect robotic arm inside Assembly Bay A.",
            ground_truth_boxes=[
                BoundingBox(x1=160, y1=240, x2=240, y2=470, label="person", track_id=10),
                BoundingBox(x1=290, y1=245, x2=370, y2=475, label="person", track_id=11),
            ],
        ),
        FrameRecord(
            frame_id="vid02_f001",
            video_id="factory_cam_02",
            scene_id="assembly_bay",
            frame_idx=1,
            timestamp_s=4.0,
            dhash_hex="b2b2b2b2b2b2b202",
            caption="Forklift enters restricted Assembly Bay A carrying heavy crate.",
            ground_truth_boxes=[
                BoundingBox(x1=180, y1=250, x2=360, y2=460, label="forklift", track_id=12),
                BoundingBox(x1=380, y1=250, x2=450, y2=480, label="person", track_id=11),
            ],
        ),
        FrameRecord(
            frame_id="vid02_f002",
            video_id="factory_cam_02",
            scene_id="assembly_bay",
            frame_idx=2,
            timestamp_s=6.0,
            dhash_hex="c3c3c3c3c3c3c304",
            caption="Forklift unloads crate inside Assembly Bay A while technician steps back.",
            ground_truth_boxes=[
                BoundingBox(x1=195, y1=255, x2=375, y2=465, label="forklift", track_id=12),
                BoundingBox(x1=470, y1=255, x2=540, y2=485, label="person", track_id=11),
            ],
        ),
        # --- Video 3: Loading Dock Night Cam (normal operation) ---
        FrameRecord(
            frame_id="vid03_f000",
            video_id="dock_cam_03",
            scene_id="loading_dock",
            frame_idx=0,
            timestamp_s=0.0,
            dhash_hex="d4d4d4d4d4d4d401",
            caption="Delivery truck parked at loading dock; pallets stacked neatly on floor.",
            ground_truth_boxes=[
                BoundingBox(x1=100, y1=120, x2=480, y2=500, label="truck", track_id=20),
                BoundingBox(x1=620, y1=350, x2=740, y2=490, label="pallet", track_id=21),
            ],
        ),
        FrameRecord(
            frame_id="vid03_f001",
            video_id="dock_cam_03",
            scene_id="loading_dock",
            frame_idx=1,
            timestamp_s=3.0,
            dhash_hex="e5e5e5e5e5e5e502",
            caption="Forklift loads pallet onto delivery truck at loading dock.",
            ground_truth_boxes=[
                BoundingBox(x1=100, y1=120, x2=480, y2=500, label="truck", track_id=20),
                BoundingBox(x1=550, y1=280, x2=720, y2=480, label="forklift", track_id=22),
            ],
        ),
        # --- Planted Anomaly 1: Near-duplicate frame (1-bit Hamming diff from vid01_f002) ---
        FrameRecord(
            frame_id="vid01_f002_dup",
            video_id="warehouse_cam_01",
            scene_id="aisle_north",
            frame_idx=2,
            timestamp_s=4.05,
            dhash_hex="2f2f2f2f2f2f2f05",  # Hamming distance = 1 from 2f2f2f2f2f2f2f04
            caption="Safety alert: worker without helmet enters restricted forklift lane.",
            ground_truth_boxes=[
                BoundingBox(x1=650, y1=270, x2=830, y2=490, label="forklift", track_id=1),
            ],
        ),
        # --- Planted Anomaly 2: Invalid bounding box (inverted x2 < x1) ---
        FrameRecord(
            frame_id="vid02_bad_bbox",
            video_id="factory_cam_02",
            scene_id="assembly_bay",
            frame_idx=9,
            timestamp_s=12.0,
            dhash_hex="9999999999999999",
            caption="Corrupted annotation frame.",
            ground_truth_boxes=[
                BoundingBox(x1=500, y1=200, x2=300, y2=400, label="person"),
            ],
        ),
        # --- Planted Anomaly 3: Unknown/proprietary license ---
        FrameRecord(
            frame_id="vid03_bad_lic",
            video_id="dock_cam_03",
            scene_id="loading_dock",
            frame_idx=8,
            timestamp_s=15.0,
            dhash_hex="8888888888888888",
            license="proprietary-unlicensed",
            caption="Unlicensed external camera clip.",
            ground_truth_boxes=[
                BoundingBox(x1=120, y1=140, x2=300, y2=420, label="truck"),
            ],
        ),
    ]

    qa_samples: list[VideoQASample] = [
        VideoQASample(
            query_id="qa_001",
            video_id="warehouse_cam_01",
            question="When did a worker without a helmet enter the restricted forklift lane?",
            expected_answer_keywords=["person_no_helmet", "forklift lane", "4.0"],
            expected_start_s=4.0,
            expected_end_s=6.0,
            relevant_frame_ids=["vid01_f002", "vid01_f003"],
        ),
        VideoQASample(
            query_id="qa_002",
            video_id="factory_cam_02",
            question="Did a forklift enter Assembly Bay A, and at what timestamp?",
            expected_answer_keywords=["forklift", "assembly bay", "4.0"],
            expected_start_s=4.0,
            expected_end_s=6.0,
            relevant_frame_ids=["vid02_f001", "vid02_f002"],
        ),
        VideoQASample(
            query_id="qa_003",
            video_id="dock_cam_03",
            question="What vehicle was parked at the loading dock while pallets were loaded?",
            expected_answer_keywords=["truck", "pallet", "loading dock"],
            expected_start_s=0.0,
            expected_end_s=3.0,
            relevant_frame_ids=["vid03_f000", "vid03_f001"],
        ),
    ]

    return frames, qa_samples
