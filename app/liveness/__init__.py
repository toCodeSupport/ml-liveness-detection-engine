"""Video/image anti-spoofing, ported from AIENDORSE_BE V1.2/BASE/LIVENESS_DETECTION.

Two CNNs (DenseNet121 and SE-ResNeXt50, trained with focal loss on face anti-spoofing data)
each give a per-frame spoof probability; the ensemble is their mean, and the liveness of the
whole video is 1 - median(per-frame spoof probability), exactly as the legacy engine stored
in AppIdVer.spoof_score.
"""
