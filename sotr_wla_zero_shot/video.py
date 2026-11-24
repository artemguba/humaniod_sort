from pathlib import Path


def make_video(directory, fps):
    import cv2
    directory = Path(directory)
    frames = sorted(directory.glob('[0-9]*_before_external.jpg'))
    if not frames:
        return None
    first = cv2.imread(str(frames[0]))
    if first is None:
        raise ValueError('Cannot read first external frame')
    h, w = first.shape[:2]
    dest = directory / 'external.mp4'
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError('MP4 encoder unavailable; JPEG frames are preserved')
    try:
        for frame in frames:
            pixels = cv2.imread(str(frame))
            if pixels is None or pixels.shape[:2] != (h, w):
                raise ValueError('Invalid frame: ' + str(frame))
            writer.write(pixels)
    finally:
        writer.release()
    return dest
