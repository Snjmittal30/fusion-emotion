"""Frozen audio and video descriptors, one vector per clip."""
import numpy as np

SR = 16000


def load_audio(path):
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=20)
    return y / (np.abs(y).max() + 1e-9)


def audio_stats(y):
    """276-d descriptor of the earlier study (time means of frame features)."""
    import librosa
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=40)
    parts = [
        mfcc,
        librosa.feature.delta(mfcc, mode="nearest"),
        librosa.feature.delta(mfcc, order=2, mode="nearest"),
        librosa.feature.chroma_stft(y=y, sr=SR),
        librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR)),
        librosa.feature.spectral_contrast(y=y, sr=SR),
        librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=SR),
        librosa.feature.zero_crossing_rate(y),
        librosa.feature.rms(y=y),
        librosa.feature.spectral_centroid(y=y, sr=SR),
    ]
    return np.concatenate([p.mean(axis=1) for p in parts]).astype(np.float32)


class Wav2Vec:
    def __init__(self, name="facebook/wav2vec2-base"):
        from transformers import AutoFeatureExtractor, AutoModel
        self.prep = AutoFeatureExtractor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()

    def __call__(self, y):
        import torch
        x = self.prep(y, sampling_rate=SR, return_tensors="pt")
        with torch.no_grad():
            h = self.model(**x).last_hidden_state[0]
        return torch.cat([h.mean(0), h.std(0)]).numpy()


class VideoEncoder:
    """Face crop -> ImageNet ResNet-18 -> mean and std over sampled frames."""

    def __init__(self, n_frames=16):
        import cv2
        import torch
        from torchvision.models import ResNet18_Weights, resnet18
        weights = ResNet18_Weights.IMAGENET1K_V1
        net = resnet18(weights=weights)
        net.fc = torch.nn.Identity()
        self.net, self.prep, self.n = net.eval(), weights.transforms(), n_frames
        self.faces = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def frames(self, path):
        import cv2
        cap, frames = cv2.VideoCapture(str(path)), []
        while True:  # FLV frame counts are unreliable, so decode every frame
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        if not frames:
            raise ValueError(f"no frames in {path}")
        idx = np.linspace(0, len(frames) - 1, self.n).round().astype(int)
        return [frames[i] for i in idx]

    def crop(self, frames):
        """One box per clip (median detection) so that the crop does not jitter."""
        import cv2
        boxes = []
        for f in frames:
            found = self.faces.detectMultiScale(
                cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(60, 60))
            if len(found):
                boxes.append(max(found, key=lambda b: b[2] * b[3]))
        if boxes:
            x, y, w, h = np.median(boxes, axis=0).astype(int)
            frames = [f[y:y + h, x:x + w] for f in frames]
        return [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames], bool(boxes)

    def __call__(self, path):
        import torch
        crops, found = self.crop(self.frames(path))
        x = torch.stack([self.prep(torch.from_numpy(c.copy()).permute(2, 0, 1))
                         for c in crops])
        with torch.no_grad():
            h = self.net(x)
        return torch.cat([h.mean(0), h.std(0)]).numpy(), found
