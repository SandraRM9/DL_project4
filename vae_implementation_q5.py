import torch
from torch import nn
import vae_components as vae_c
from torchvision.utils import save_image


class VAE(nn.Module):

    #constructor and initialization of the VAE class. It takes two optional parameters: latent_dim (default value is 16) 
    # and output (default value is "bernoulli"). The constructor initializes the encoder and decoder components of the VAE 
    # using the specified latent dimension and output type.
    def __init__(self, latent_dim=16, output="bernoulli"):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = vae_c.Encoder(latent_dim)
        self.decoder = vae_c.Decoder(latent_dim, output)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        #Use the reparameterization trick to sample from the latent space using the mean and log variance obtained from the encoder.
        z = vae_c.sample(mu, logvar) 
        return self.decoder(z)

    @torch.no_grad()
    #Generate new samples from the VAE by sampling from the latent space and passing the samples through the decoder.
    def sample(self, n):
        weights = next(self.parameters())
        z = torch.randn(
            n, self.latent_dim, device=weights.device, dtype=weights.dtype
        )
        return self.decoder(z).sample()


if __name__ == "__main__":
    # Two test images with one grayscale channel.
    x = torch.zeros(2, 1, 28, 28)

    for output in ("bernoulli", "categorical"):
        print("\nTesting", output)
        vae = VAE(output=output)

        # Reconstruct the two input images.
        distribution = vae(x)
        reconstructions = distribution.sample()
        print("Reconstructed images:", reconstructions.shape)

        # Generate two new images from the prior.
        new_images = vae.sample(2)
        print("New images:", new_images.shape)

                # Generate two new images from the prior.
        new_images = vae.sample(2)
        print("New images:", new_images.shape)

        # Save the reconstructions and the images generated from the prior.
        reconstructed = reconstructions.float()
        generated = new_images.float()

        if output == "categorical":
            reconstructed = reconstructed / 255.0
            generated = generated / 255.0

        save_image(reconstructed.unsqueeze(1),
            f"q5_{output}_reconstructions.png",
            nrow=2,
        )
        save_image(generated.unsqueeze(1),
            f"q5_{output}_new_images.png",
            nrow=2,
        )