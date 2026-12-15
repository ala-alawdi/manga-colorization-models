import os
import shutil
import datsets.load_from_disk


source = "another location"
destination = "/content/hardrive/"

if not os.path.exists():
    shutil.copytree(source, destination)

dataset = datasets.load_from_disk(distination)