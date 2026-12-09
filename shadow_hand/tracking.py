"""MediaPipe hand-tracking wrapper used by the Shadow Hand control loop.

Owns the camera and MediaPipe `Hands` instance as module-level singletons.
Provides a `FrameTracker` background thread that runs camera + MediaPipe in
parallel with the main loop and publishes the latest result via a single-slot
queue. The main loop reads non-blocking and stays at its target rate even when
MediaPipe inference takes 30-50 ms per frame.
"""
import logging
import queue
import threading
import time

import cv2
import mediapipe as mp
import numpy as np

log = logging.getLogger(__name__)

mp_hands = mp.solutions.hands
hands = None
cap = None

# The robot is a right Shadow Hand and the retargeting assumes a right hand
# (signed spreads, wrist tilt, the calibration overlay), so only the right
# hand drives it. MediaPipe labels handedness assuming a mirrored (selfie)
# image, and the frame is mirrored before inference, so "Right" is the user's
# real right hand.
CONTROL_HAND = "Right"


def select_hand(labels: list[str | None], want: str = CONTROL_HAND) -> int | None:
    """Index of the first detected hand labelled `want`, or None."""
    for i, label in enumerate(labels):
        if label == want:
            return i
    return None


def init_camera(camera_index: int = 0, width: int = 640, height: int = 480) -> None:
    """Open the webcam and create a MediaPipe Hands detector. Idempotent."""
    global hands, cap
    if cap is not None:
        return
    log.info("opening camera index=%d (%dx%d)", camera_index, width, height)
    hands = mp_hands.Hands(
        static_image_mode=False,
        # Two, so the right hand is found even when both are in view.
        max_num_hands=2,
        min_detection_confidence=0.7,
    )
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise RuntimeError(f"failed to open camera index {camera_index}")
    log.info(
        "camera delivers %dx%d",
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )


def release() -> None:
    global cap
    if cap is not None:
        cap.release()
        cap = None
    cv2.destroyAllWindows()


def safe_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm < 1e-6:
        return vec * 0.0
    return vec / norm


class FrameTracker:
    """Background thread: camera + MediaPipe -> single-slot queue of latest result.

    Decouples perception from the control loop. The control loop calls
    `latest()` non-blocking; the tracker thread runs as fast as the camera
    and MediaPipe allow, dropping stale frames so the consumer only ever
    sees the freshest result.

    Each result is `(frame_with_skeleton, keypoints, handedness)`:
      - frame:      BGR numpy array, already mirrored, with skeleton drawn
                    when a hand was detected. Send straight to a preview window.
      - keypoints:  (21, 3) normalized xyz landmarks of the *right* hand,
                    or None when no right hand is in view.
      - handedness: label of the hand used ("Right"), else the label of a
                    hand that was seen but ignored ("Left"), else None.
    """

    def __init__(self) -> None:
        self._queue: "queue.Queue[tuple]" = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.frames_processed = 0
        self.frames_dropped = 0

    def start(self) -> None:
        if cap is None or hands is None:
            raise RuntimeError("call init_camera() before FrameTracker.start()")
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="frame-tracker", daemon=True
        )
        self._thread.start()
        log.info("frame tracker thread started")

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                log.warning("frame tracker did not stop within %.1fs", timeout)
            self._thread = None

    def latest(self):
        """Return the freshest (frame, keypoints, handedness) or None if no
        new result is available since the last call."""
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def _run(self) -> None:
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            keypoints = None
            handedness = None
            if results.multi_hand_landmarks:
                labels = [
                    h.classification[0].label for h in (results.multi_handedness or [])
                ]
                chosen = select_hand(labels)
                for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    if i == chosen:
                        mp.solutions.drawing_utils.draw_landmarks(
                            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                        )
                    else:  # ignored hands in a muted style
                        muted = mp.solutions.drawing_utils.DrawingSpec(
                            color=(110, 110, 110), thickness=1, circle_radius=1
                        )
                        mp.solutions.drawing_utils.draw_landmarks(
                            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS, muted, muted
                        )
                if chosen is not None:
                    lm = results.multi_hand_landmarks[chosen]
                    keypoints = np.array([[p.x, p.y, p.z] for p in lm.landmark])
                    handedness = CONTROL_HAND
                    status_text = f"{CONTROL_HAND} hand detected"
                    status_color = (80, 255, 120)
                else:
                    handedness = labels[0] if labels else None
                    status_text = f"{handedness or 'Unknown'} hand ignored - show your right hand"
                    status_color = (60, 170, 255)
            else:
                status_text = "No hand detected"
                status_color = (90, 190, 255)

            cv2.putText(
                frame,
                status_text,
                (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                status_color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"processed={self.frames_processed} dropped={self.frames_dropped}",
                (16, 54),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (180, 220, 255),
                1,
                cv2.LINE_AA,
            )

            # Single-slot queue: drop the previous frame if the consumer
            # hasn't picked it up yet.
            try:
                self._queue.get_nowait()
                self.frames_dropped += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait((frame, keypoints, handedness))
            except queue.Full:
                # Race: consumer put one back? Fine, just drop ours.
                pass
            self.frames_processed += 1
        log.info("frame tracker stopped (processed=%d, dropped=%d)",
                 self.frames_processed, self.frames_dropped)
