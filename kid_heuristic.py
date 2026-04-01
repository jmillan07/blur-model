"""
Heurística niño vs adulto por tamaño del rostro en el frame (sin modelo de edad).

Regla: rostro más pequeño en relación al frame → se trata como "niño" y se blurrea.
Modos: height | area | both | either | all_faces
"""
from __future__ import annotations

from typing import Any, List, Optional, Tuple
import math

import cv2

from config import settings

FaceBox = Tuple[int, int, int, int]


def clip_bbox(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 <= x1:
        x2 = min(w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1)
    return x1, y1, x2, y2


def bbox_face_ratios(
    frame_h: int,
    frame_w: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> tuple[float, float]:
    x1, y1, x2, y2 = clip_bbox(x1, y1, x2, y2, frame_w, frame_h)
    bbox_h = max(1, y2 - y1)
    bbox_w = max(1, x2 - x1)
    height_ratio = bbox_h / float(frame_h)
    area_ratio = (bbox_h * bbox_w) / float(frame_h * frame_w)
    return height_ratio, area_ratio


def is_child_face_by_ratios(
    height_ratio: float,
    area_ratio: float,
    decision_mode: str,
    height_ratio_thr: float,
    area_ratio_thr: float,
) -> bool:
    decision_mode = (decision_mode or "").lower().strip()
    h_ok = height_ratio <= height_ratio_thr
    a_ok = area_ratio <= area_ratio_thr
    if decision_mode == "height":
        return h_ok
    if decision_mode == "area":
        return a_ok
    if decision_mode == "both":
        return h_ok and a_ok
    if decision_mode == "either":
        return h_ok or a_ok
    return h_ok


def iou_xyxy(a: FaceBox, b: FaceBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(1, (ax2 - ax1) * (ay2 - ay1))
    ba = max(1, (bx2 - bx1) * (by2 - by1))
    union = aa + ba - inter
    return inter / float(union)


def expand_xyxy(box: FaceBox, frame_w: int, frame_h: int, ratio: float) -> FaceBox:
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    mx = int(bw * ratio * 0.5)
    my = int(bh * ratio * 0.5)
    return clip_bbox(x1 - mx, y1 - my, x2 + mx, y2 + my, frame_w, frame_h)


def expand_xyxy_lateral(box: FaceBox, frame_w: int, frame_h: int, lateral_ratio: float) -> FaceBox:
    """Solo ensancha en X (lentes / monturas suelen quedar fuera de la caja cara)."""
    if lateral_ratio <= 0:
        return clip_bbox(box[0], box[1], box[2], box[3], frame_w, frame_h)
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    mx = int(bw * float(lateral_ratio) * 0.5)
    return clip_bbox(x1 - mx, y1, x2 + mx, y2, frame_w, frame_h)


def shrink_xyxy(box: FaceBox, frame_w: int, frame_h: int, shrink_ratio: float) -> FaceBox:
    """Encoge la bbox hacia el centro para que el blur no sea tan grande."""
    if shrink_ratio <= 0:
        return clip_bbox(box[0], box[1], box[2], box[3], frame_w, frame_h)
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    sx = int(bw * float(shrink_ratio))
    sy = int(bh * float(shrink_ratio))
    return clip_bbox(x1 + sx, y1 + sy, x2 - sx, y2 - sy, frame_w, frame_h)


def _blur_roi_gaussian(img, x1: int, y1: int, x2: int, y2: int, blur_strength: int) -> None:
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return
    roi_h, roi_w = roi.shape[:2]
    max_k = min(roi_h, roi_w)
    k = min(int(blur_strength), int(((max_k // 2) * 2) + 1))
    if k < 1:
        return
    if k % 2 == 0:
        k -= 1
    if k < 1:
        return
    img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)


def _blur_kid_face_roi(
    img,
    box: FaceBox,
    frame_w: int,
    frame_h: int,
    blur_strength: int,
    blur_pre_expand_ratio: float,
    blur_shrink_ratio: float,
    blur_passes: int,
    pre_expand_down_extra_ratio: float = 0.0,
    pre_expand_lateral_ratio: float = 0.0,
) -> None:
    """Expande la caja (poses / barbilla / lentes), opcionalmente encoge al centro, varias pasadas de Gaussian."""
    x1, y1, x2, y2 = box
    if float(blur_pre_expand_ratio) > 0:
        x1, y1, x2, y2 = expand_xyxy((x1, y1, x2, y2), frame_w, frame_h, float(blur_pre_expand_ratio))
    if float(pre_expand_lateral_ratio) > 0:
        x1, y1, x2, y2 = expand_xyxy_lateral(
            (x1, y1, x2, y2), frame_w, frame_h, float(pre_expand_lateral_ratio)
        )
    if float(pre_expand_down_extra_ratio) > 0:
        bh = max(1, y2 - y1)
        dy = int(bh * float(pre_expand_down_extra_ratio))
        x1, y1, x2, y2 = clip_bbox(x1, y1, x2, y2 + dy, frame_w, frame_h)
    sx1, sy1, sx2, sy2 = shrink_xyxy((x1, y1, x2, y2), frame_w, frame_h, float(blur_shrink_ratio))
    n = max(1, int(blur_passes))
    for _ in range(n):
        _blur_roi_gaussian(img, sx1, sy1, sx2, sy2, blur_strength)


def _collect_face_boxes(
    results,
    face_class_id: Optional[int],
    frame_w: int,
    frame_h: int,
) -> tuple[List[FaceBox], List[float]]:
    out: List[FaceBox] = []
    confs: List[float] = []
    for r in results:
        boxes = getattr(r, "boxes", None)
        if boxes is None:
            continue
        xyxy = getattr(boxes, "xyxy", None)
        clss = getattr(boxes, "cls", None)
        conf = getattr(boxes, "conf", None)
        n = len(boxes)
        if xyxy is None or n == 0:
            continue
        for i in range(n):
            cls_id = None
            try:
                if clss is not None and len(clss) > i:
                    cls_id = int(clss[i])
            except Exception:
                cls_id = None
            if face_class_id is not None and (cls_id is None or cls_id != face_class_id):
                continue
            x1, y1, x2, y2 = [int(c) for c in xyxy[i]]
            x1, y1, x2, y2 = clip_bbox(x1, y1, x2, y2, frame_w, frame_h)
            out.append((x1, y1, x2, y2))
            c = 1.0
            try:
                if conf is not None and len(conf) > i:
                    c = float(conf[i])
            except Exception:
                c = 1.0
            confs.append(c)
    return out, confs


def _mask_exclude_n_largest_faces(
    faces: List[FaceBox],
    heuristic_kid: List[bool],
    n_exclude: int,
    min_faces: int,
) -> None:
    """
    Marca como no-niño las N caras de mayor área de bbox (p. ej. tutor en primer plano).
    Solo aplica si hay al menos `min_faces` detecciones en el cuadro.
    """
    if n_exclude <= 0 or len(faces) < min_faces or len(heuristic_kid) != len(faces):
        return
    areas: List[tuple[int, int]] = []
    for i, (x1, y1, x2, y2) in enumerate(faces):
        a = max(1, (x2 - x1) * (y2 - y1))
        areas.append((i, a))
    areas.sort(key=lambda t: t[1], reverse=True)
    for k in range(min(n_exclude, len(areas))):
        heuristic_kid[areas[k][0]] = False


def _apply_temporal_blur(
    img,
    faces: List[FaceBox],
    face_confs: List[float],
    blur_strength: int,
    frame_h: int,
    frame_w: int,
    blur_all_faces: bool,
    decision_mode: str,
    eff_h_thr: float,
    eff_a_thr: float,
    temporal_state: dict,
    exclude_n_largest_faces: int = 0,
    exclude_largest_min_face_count: int = 2,
    min_face_confidence: float = 0.0,
    adult_min_height_ratio: float = 1.0,
    adult_min_area_ratio: float = 1.0,
    adult_persist_enabled: bool = True,
    adult_topk_enabled: bool = True,
    adult_topk_per_frame: int = 1,
    adult_topk_min_face_count: int = 2,
    adult_topk_min_hits: int = 30,
    rel_max_area_to_adult: float = 1.0,
    rel_max_height_to_adult: float = 1.0,
    static_suppress_enabled: bool = True,
    static_move_px: int = 6,
    static_min_frames: int = 25,
    blur_shrink_ratio: float = 0.0,
    blur_pre_expand_ratio: float = 0.0,
    blur_pre_expand_down_extra_ratio: float = 0.0,
    blur_pre_expand_lateral_ratio: float = 0.0,
    blur_passes: int = 1,
) -> tuple[int, int]:
    ttl_max = int(getattr(settings, "KID_TEMPORAL_TTL_FRAMES", 15))
    expand_r = float(getattr(settings, "KID_TEMPORAL_EXPAND_RATIO", 0.4))
    sticky_iou = float(getattr(settings, "KID_TEMPORAL_STICKY_IOU", 0.1))
    ghost_match = float(getattr(settings, "KID_TEMPORAL_GHOST_MATCH_IOU", 0.05))
    max_ghosts = int(getattr(settings, "KID_TEMPORAL_MAX_GHOSTS", 48))

    ghosts: List[dict] = temporal_state.setdefault("ghosts", [])
    for g in ghosts:
        g["ttl"] -= 1
        g["miss"] = int(g.get("miss", 0)) + 1
    ghosts[:] = [g for g in ghosts if g["ttl"] > 0]

    n = len(faces)
    # índices de las caras más grandes del cuadro (candidato a tutor/adulto)
    topk_idx: set[int] = set()
    adult_ref_area = None
    adult_ref_h = None
    if adult_topk_enabled and n >= int(adult_topk_min_face_count) and int(adult_topk_per_frame) > 0:
        areas = []
        for i, (x1, y1, x2, y2) in enumerate(faces):
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            a = max(1, w * h)
            areas.append((i, a, h))
        areas.sort(key=lambda t: t[1], reverse=True)
        # Referencia del adulto del cuadro = cara de mayor área
        adult_ref_area = float(areas[0][1])
        adult_ref_h = float(areas[0][2])
        for k in range(min(int(adult_topk_per_frame), len(areas))):
            topk_idx.add(int(areas[k][0]))
    heuristic_kid = []
    for i, (x1, y1, x2, y2) in enumerate(faces):
        if blur_all_faces:
            heuristic_kid.append(True)
        else:
            c = float(face_confs[i]) if i < len(face_confs) else 1.0
            if c < float(min_face_confidence):
                heuristic_kid.append(False)
                continue
            hr, ar = bbox_face_ratios(frame_h, frame_w, x1, y1, x2, y2)
            # No blur adultos por tamaño (cara grande)
            if hr >= float(adult_min_height_ratio) or ar >= float(adult_min_area_ratio):
                heuristic_kid.append(False)
                continue
            # No blur "casi-adultos" por tamaño relativo al adulto de referencia del cuadro
            if adult_ref_area is not None and adult_ref_h is not None:
                bw = max(1, x2 - x1)
                bh = max(1, y2 - y1)
                ba = float(bw * bh)
                if (
                    ba >= float(adult_ref_area) * float(rel_max_area_to_adult)
                    or float(bh) >= float(adult_ref_h) * float(rel_max_height_to_adult)
                ):
                    heuristic_kid.append(False)
                    continue
            heuristic_kid.append(
                is_child_face_by_ratios(hr, ar, decision_mode, eff_h_thr, eff_a_thr)
            )

    if not blur_all_faces:
        _mask_exclude_n_largest_faces(
            faces,
            heuristic_kid,
            int(exclude_n_largest_faces),
            int(exclude_largest_min_face_count),
        )

    blur_idx = [False] * n
    for i in range(n):
        if heuristic_kid[i]:
            blur_idx[i] = True
            continue
        if blur_all_faces:
            continue
        box = faces[i]
        for g in ghosts:
            # Si el track fue adulto, no blur nunca
            if (adult_persist_enabled or adult_topk_enabled) and g.get("is_adult"):
                if iou_xyxy(box, tuple(g["xyxy"])) >= 0.25:
                    blur_idx[i] = False
                    break
            eg = expand_xyxy(tuple(g["xyxy"]), frame_w, frame_h, expand_r)
            if iou_xyxy(box, eg) >= sticky_iou:
                blur_idx[i] = True
                break

    # Actualizar "vistos recientemente" para ghosts: si alguna cara actual coincide con el ghost,
    # reseteamos el contador de miss. Esto evita que queden cuadros fijos cuando el niño se movió.
    for g in ghosts:
        eg = expand_xyxy(tuple(g["xyxy"]), frame_w, frame_h, expand_r)
        if any(iou_xyxy(f, eg) >= ghost_match for f in faces):
            g["miss"] = 0

    # Suprimir tracks estáticos (ej. caras en pósters/dibujos) si están activos
    if static_suppress_enabled and not blur_all_faces:
        for i in range(n):
            if not blur_idx[i]:
                continue
            box = faces[i]
            for g in ghosts:
                if not g.get("is_static"):
                    continue
                if iou_xyxy(box, tuple(g["xyxy"])) >= 0.25:
                    blur_idx[i] = False
                    break

    to_blur: List[FaceBox] = [faces[i] for i in range(n) if blur_idx[i]]

    if not blur_all_faces:
        miss_max = int(getattr(settings, "KID_TEMPORAL_GHOST_MAX_MISS_FRAMES", 3))
        for g in ghosts:
            if static_suppress_enabled and g.get("is_static"):
                continue
            # No dibujar ghosts "viejos" (evita cuadros fijos cuando la persona se movió).
            if int(g.get("miss", 0)) > miss_max:
                continue
            eg = expand_xyxy(tuple(g["xyxy"]), frame_w, frame_h, expand_r)
            matched = any(iou_xyxy(f, eg) >= ghost_match for f in faces)
            if not matched:
                to_blur.append(eg)

    for x1, y1, x2, y2 in to_blur:
        _blur_kid_face_roi(
            img,
            (x1, y1, x2, y2),
            frame_w,
            frame_h,
            blur_strength,
            float(blur_pre_expand_ratio),
            float(blur_shrink_ratio),
            int(blur_passes),
            float(blur_pre_expand_down_extra_ratio),
            float(blur_pre_expand_lateral_ratio),
        )

    for i in range(n):
        if not blur_idx[i]:
            continue
        box = faces[i]
        best_j = -1
        best_iou = 0.0
        for j, g in enumerate(ghosts):
            v = iou_xyxy(box, tuple(g["xyxy"]))
            if v > best_iou:
                best_iou, best_j = v, j
        if best_j >= 0 and best_iou >= 0.2:
            ghosts[best_j]["xyxy"] = list(box)
            ghosts[best_j]["ttl"] = ttl_max
            # marcar adulto por tamaño y persistir
            if adult_persist_enabled and not blur_all_faces:
                hr, ar = bbox_face_ratios(frame_h, frame_w, box[0], box[1], box[2], box[3])
                if hr >= float(adult_min_height_ratio) or ar >= float(adult_min_area_ratio):
                    ghosts[best_j]["is_adult"] = True
            # marcar adulto por ranking top-K (tutor en clase)
            if adult_topk_enabled and not blur_all_faces:
                if i in topk_idx:
                    ghosts[best_j]["adult_topk_hits"] = int(ghosts[best_j].get("adult_topk_hits", 0)) + 1
                if int(ghosts[best_j].get("adult_topk_hits", 0)) >= int(adult_topk_min_hits):
                    ghosts[best_j]["is_adult"] = True
            # actualizar movimiento para detección de estáticos
            if static_suppress_enabled:
                cx = (box[0] + box[2]) * 0.5
                cy = (box[1] + box[3]) * 0.5
                px = ghosts[best_j].get("last_cx", cx)
                py = ghosts[best_j].get("last_cy", cy)
                moved = math.hypot(float(cx) - float(px), float(cy) - float(py))
                ghosts[best_j]["last_cx"] = float(cx)
                ghosts[best_j]["last_cy"] = float(cy)
                if moved < float(static_move_px):
                    ghosts[best_j]["static_frames"] = int(ghosts[best_j].get("static_frames", 0)) + 1
                else:
                    ghosts[best_j]["static_frames"] = 0
                if int(ghosts[best_j].get("static_frames", 0)) >= int(static_min_frames):
                    ghosts[best_j]["is_static"] = True
        else:
            g = {"xyxy": list(box), "ttl": ttl_max}
            g["miss"] = 0
            if adult_persist_enabled and not blur_all_faces:
                hr, ar = bbox_face_ratios(frame_h, frame_w, box[0], box[1], box[2], box[3])
                g["is_adult"] = bool(hr >= float(adult_min_height_ratio) or ar >= float(adult_min_area_ratio))
            if adult_topk_enabled and not blur_all_faces:
                g["adult_topk_hits"] = 1 if i in topk_idx else 0
                if int(g.get("adult_topk_hits", 0)) >= int(adult_topk_min_hits):
                    g["is_adult"] = True
            if static_suppress_enabled:
                cx = (box[0] + box[2]) * 0.5
                cy = (box[1] + box[3]) * 0.5
                g.update(
                    {
                        "last_cx": float(cx),
                        "last_cy": float(cy),
                        "static_frames": 0,
                        "is_static": False,
                    }
                )
            ghosts.append(g)

    while len(ghosts) > max_ghosts:
        ghosts.sort(key=lambda g: g["ttl"])
        ghosts.pop(0)

    kid_faces = sum(blur_idx)
    return n, kid_faces


def get_face_class_id(yolo_model: Any) -> Optional[int]:
    """
    Id de clase `face` para filtrar cajas (p. ej. ignorar `license_plate`).
    None = no filtrar por cls: modelo de una sola clase (cualquier caja cuenta) o ONNX
    donde `cls` viene mal decodificado frente a Ultralytics.
    """
    try:
        names = getattr(yolo_model, "names", None)
        if not names:
            return None
        if len(names) == 1:
            return None
        for cid, name in names.items():
            if str(name).lower() == "face":
                return int(cid)
    except Exception:
        return None
    return None


def apply_obfuscation_children_only(
    img,
    results,
    yolo_model: Any,
    blur_strength: int,
    decision_mode: str = settings.KID_DECISION_MODE,
    height_ratio_thr: float = settings.KID_FACE_HEIGHT_RATIO_THRESHOLD,
    area_ratio_thr: float = settings.KID_FACE_AREA_RATIO_THRESHOLD,
    lenient_ratio_mult: float = settings.KID_LENIENT_RATIO_MULT,
    temporal_state: Optional[dict] = None,
    exclude_n_largest_faces: int = 0,
    exclude_largest_min_face_count: int = 2,
    min_face_confidence: float = settings.KID_MIN_FACE_CONFIDENCE,
    adult_min_height_ratio: float = settings.KID_ADULT_MIN_FACE_HEIGHT_RATIO,
    adult_min_area_ratio: float = settings.KID_ADULT_MIN_FACE_AREA_RATIO,
    adult_persist_enabled: bool = settings.KID_ADULT_PERSIST_ENABLED,
    adult_topk_enabled: bool = settings.KID_ADULT_TOPK_ENABLED,
    adult_topk_per_frame: int = settings.KID_ADULT_TOPK_PER_FRAME,
    adult_topk_min_face_count: int = settings.KID_ADULT_TOPK_MIN_FACE_COUNT,
    adult_topk_min_hits: int = settings.KID_ADULT_TOPK_MIN_HITS,
    rel_max_area_to_adult: float = settings.KID_REL_MAX_AREA_TO_ADULT,
    rel_max_height_to_adult: float = settings.KID_REL_MAX_HEIGHT_TO_ADULT,
    static_suppress_enabled: bool = settings.KID_STATIC_SUPPRESS_ENABLED,
    static_move_px: int = settings.KID_STATIC_MOVE_PX,
    static_min_frames: int = settings.KID_STATIC_MIN_FRAMES,
    blur_shrink_ratio: float = settings.KID_BLUR_SHRINK_RATIO,
    blur_pre_expand_ratio: float = settings.KID_BLUR_PRE_EXPAND_RATIO,
    blur_pre_expand_down_extra_ratio: float = settings.KID_BLUR_PRE_EXPAND_DOWN_EXTRA_RATIO,
    blur_pre_expand_lateral_ratio: float = settings.KID_BLUR_PRE_EXPAND_LATERAL_RATIO,
    blur_passes: int = settings.KID_BLUR_PASSES,
) -> dict:
    """
    Blur solo cajas clase `face` que pasen la heurística de "niño".
    Modo all_faces: blurrea todas las caras detectadas (sin heurística).

    Si temporal_state es un dict (mismo objeto en cada cuadro del vídeo), aplica
    memoria temporal: sigue blurriendo zonas recientes aunque YOLO falle un instante
    o la cabeza se mueva (reduce rostros visibles entre cuadros).

    exclude_n_largest_faces: en cada cuadro, no tratar como niño las N caras más grandes
    (si hay al menos exclude_largest_min_face_count caras), típico tutor en clase.
    """
    if img is None:
        return {"total_faces": 0, "kid_faces": 0, "img": img}

    frame_h, frame_w = img.shape[:2]
    face_class_id = get_face_class_id(yolo_model)
    decision_mode = (decision_mode or "").lower().strip()
    blur_all_faces = decision_mode == "all_faces"
    mult = max(1.0, float(lenient_ratio_mult))
    eff_h_thr = float(height_ratio_thr) * mult
    eff_a_thr = float(area_ratio_thr) * mult

    faces, confs = _collect_face_boxes(results, face_class_id, frame_w, frame_h)

    ex_n = int(exclude_n_largest_faces)
    ex_min = int(exclude_largest_min_face_count)

    if temporal_state is not None:
        total_faces, kid_faces = _apply_temporal_blur(
            img,
            faces,
            confs,
            blur_strength,
            frame_h,
            frame_w,
            blur_all_faces,
            decision_mode,
            eff_h_thr,
            eff_a_thr,
            temporal_state,
            exclude_n_largest_faces=ex_n,
            exclude_largest_min_face_count=ex_min,
            min_face_confidence=float(min_face_confidence),
            adult_min_height_ratio=float(adult_min_height_ratio),
            adult_min_area_ratio=float(adult_min_area_ratio),
            adult_persist_enabled=bool(adult_persist_enabled),
            adult_topk_enabled=bool(adult_topk_enabled),
            adult_topk_per_frame=int(adult_topk_per_frame),
            adult_topk_min_face_count=int(adult_topk_min_face_count),
            adult_topk_min_hits=int(adult_topk_min_hits),
            rel_max_area_to_adult=float(rel_max_area_to_adult),
            rel_max_height_to_adult=float(rel_max_height_to_adult),
            static_suppress_enabled=bool(static_suppress_enabled),
            static_move_px=int(static_move_px),
            static_min_frames=int(static_min_frames),
            blur_shrink_ratio=float(blur_shrink_ratio),
            blur_pre_expand_ratio=float(blur_pre_expand_ratio),
            blur_pre_expand_down_extra_ratio=float(blur_pre_expand_down_extra_ratio),
            blur_pre_expand_lateral_ratio=float(blur_pre_expand_lateral_ratio),
            blur_passes=int(blur_passes),
        )
        return {"total_faces": total_faces, "kid_faces": kid_faces, "img": img}

    total_faces = len(faces)
    kid_faces = 0
    if blur_all_faces:
        for x1, y1, x2, y2 in faces:
            kid_faces += 1
            _blur_kid_face_roi(
                img,
                (x1, y1, x2, y2),
                frame_w,
                frame_h,
                blur_strength,
                float(blur_pre_expand_ratio),
                float(blur_shrink_ratio),
                int(blur_passes),
                float(blur_pre_expand_down_extra_ratio),
                float(blur_pre_expand_lateral_ratio),
            )
        return {"total_faces": total_faces, "kid_faces": kid_faces, "img": img}

    heuristic_kid: List[bool] = []
    min_c = float(min_face_confidence)
    adult_ref_area = None
    adult_ref_h = None
    if faces:
        ref = sorted(
            [(max(1, (x2 - x1) * (y2 - y1)), max(1, y2 - y1)) for (x1, y1, x2, y2) in faces],
            key=lambda t: t[0],
            reverse=True,
        )[0]
        adult_ref_area = float(ref[0])
        adult_ref_h = float(ref[1])
    for i, (x1, y1, x2, y2) in enumerate(faces):
        c = float(confs[i]) if i < len(confs) else 1.0
        if c < min_c:
            heuristic_kid.append(False)
            continue
        hr, ar = bbox_face_ratios(frame_h, frame_w, x1, y1, x2, y2)
        # Nunca blur adultos por tamaño (cara grande)
        if hr >= float(adult_min_height_ratio) or ar >= float(adult_min_area_ratio):
            heuristic_kid.append(False)
            continue
        # Nunca blur caras "casi-adultas" por tamaño relativo al mayor rostro del cuadro
        if adult_ref_area is not None and adult_ref_h is not None:
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            ba = float(bw * bh)
            if (
                ba >= float(adult_ref_area) * float(rel_max_area_to_adult)
                or float(bh) >= float(adult_ref_h) * float(rel_max_height_to_adult)
            ):
                heuristic_kid.append(False)
                continue
        heuristic_kid.append(
            is_child_face_by_ratios(hr, ar, decision_mode, eff_h_thr, eff_a_thr)
        )
    _mask_exclude_n_largest_faces(faces, heuristic_kid, ex_n, ex_min)

    for i, (x1, y1, x2, y2) in enumerate(faces):
        if not heuristic_kid[i]:
            continue
        kid_faces += 1
        _blur_kid_face_roi(
            img,
            (x1, y1, x2, y2),
            frame_w,
            frame_h,
            blur_strength,
            float(blur_pre_expand_ratio),
            float(blur_shrink_ratio),
            int(blur_passes),
            float(blur_pre_expand_down_extra_ratio),
            float(blur_pre_expand_lateral_ratio),
        )

    return {"total_faces": total_faces, "kid_faces": kid_faces, "img": img}
