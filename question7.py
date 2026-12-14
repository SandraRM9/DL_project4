# question 7: train vae

from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torchvision.utils import save_image
from vae_implementation_q5 import VAE
from question6 import loaders, epoch, train

# plot loss curves
def plot_loss(history, path, output):
    epochs = range(1, len(history["train"]) + 1)
    titles = ("Negative ELBO", "Reconstruction", "KL divergence")

    fig, axes = plt.subplots(1, 3, figsize=(10,3))
    for i, ax in enumerate(axes):
        ax.plot(epochs, [result[i] for result in history["train"]], label="train")
        ax.plot(epochs, [result[i] for result in history["val"]], label="validation")
        ax.set_title(titles[i])
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("loss per image")
    axes[0].legend()

    fig.suptitle(f"VAE training ({output})")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

if __name__ == "__main__":
    folder = Path("results")
    folder.mkdir(exist_ok=True)

    torch.manual_seed(42)
    train_loader, val_loader, test_loader = loaders()

    for output in ("bernoulli", "categorical"):
        print("\nTraining", output)
        vae = VAE(output=output)

        history = train(vae, train_loader, val_loader, output, epochs=10)
        test_result = epoch(vae, test_loader, output)
        print("Test loss:", round(test_result[0], 2))

        plot_loss(history, folder / f"q7_{output}_loss_curves.png", output)

        vae.eval()
        with torch.no_grad():
            x, _ = next(iter(test_loader))
            x = x[:8]
            reconstructions = vae(x).sample()

            new_images = vae.sample(64)

            reconstructed = reconstructions.float()
            generated = new_images.float()

            if output == "categorical":
                reconstructed = reconstructed / 255.0
                generated = generated / 255.0

            save_image(torch.cat([x, reconstructed.unsqueeze(1)]),
                       folder / f"q7_{output}_reconstructions.png", nrow=8,)

            save_image(generated.unsqueeze(1),
                       folder / f"q7_{output}_new_images.png", nrow=8,)