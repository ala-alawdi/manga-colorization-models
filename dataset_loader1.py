import os

os.environ["HF_HOME"] = "D:/ECS174/Final_Project/Dataset"
os.environ["HF_HUB_OFFLINE"] = "1"

from datasets import load_dataset
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader


dataset = load_dataset("MichaelP84/manga-colorization-dataset")

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

######## Splitting the dataset 80% train, 10% validation and 10% test ########

split = dataset["train"].train_test_split(test_size = 0.2, seed =42)

train_dataset = split["train"]
remaining_dataset = split["test"]

split = remaining_dataset.train_test_split(test_size = 0.5, seed = 42)

val_dataset = split["train"]
test_dataset = split["test"]


class MangaDataset(Dataset):

    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):

        sample = self.dataset[index]

        bw_image = sample["bw_image"]
        color_image = sample["color_image"]

        if color_image.mode != "RGB":
            color_image = color_image.convert("RGB")

        bw_image = self.transform(bw_image)
        color_image = self.transform(color_image)

        return bw_image, color_image


train_data = MangaDataset(train_dataset, transform)
val_data = MangaDataset(val_dataset, transform = transform)
test_data = MangaDataset(test_dataset, transform)

batch_size = 16
train_loader = DataLoader(train_data, batch_size = batch_size, shuffle = True, num_workers = 2, pin_memory = True, persistent_workers = True)
val_loader = DataLoader(val_data, batch_size= batch_size, shuffle=False, num_workers= 2, pin_memory = True, persistent_workers= True)
test_loader = DataLoader(test_data, batch_size = batch_size, shuffle = False, num_workers= 2, pin_memory = True, persistent_workers= True)






