"""Persist lossless aligned RGB until all E3 models finish a photo."""


import numpy as np

from _e2_results import fingerprint, sha256


class PreparedImages:
    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(exist_ok=True)

    def path(self, image_id, condition):
        return self.directory / f"{fingerprint((image_id, condition))}.npy"

    def metadata(self, image_id):
        return self.directory / f"{fingerprint(image_id)}.json"

    def write(self, image_id, aligned):
        hashes = {}
        for condition in ("C1", "C2"):
            if condition not in aligned:
                continue
            path = self.path(image_id, condition)
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.save(stream, aligned[condition], allow_pickle=False)
            temporary.replace(path)
            hashes[condition] = sha256(path)
        return hashes

    def read(self, image_id, condition, geometry):
        path = self.path(image_id, condition)
        if sha256(path) != geometry["prepared_rgb"][condition]:
            raise ValueError(f"Prepared RGB checksum differs: {image_id}/{condition}")
        image = np.load(path, allow_pickle=False)
        width, height = geometry["conditions"][condition]["output_size"]
        if image.dtype != np.uint8 or image.shape != (height, width, 3):
            raise ValueError(f"Prepared RGB differs from geometry: {image_id}/{condition}")
        return image

    def discard(self, image_ids):
        for image_id in image_ids:
            metadata = self.metadata(image_id)
            metadata.unlink(missing_ok=True)
            metadata.with_suffix(".tmp").unlink(missing_ok=True)
            for condition in ("C1", "C2"):
                path = self.path(image_id, condition)
                path.unlink(missing_ok=True)
                path.with_suffix(".tmp").unlink(missing_ok=True)
