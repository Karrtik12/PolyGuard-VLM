import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer

class MultilingualMultimodalExtractor(nn.Module):
    """
    Extracts aligned dense embeddings from multilingual text inputs 
    and images using LaBSE and visual projection.
    """
    def __init__(self, text_model_name: str = "sentence-transformers/LaBSE"):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # LaBSE supports 109+ languages aligned into a shared vector space
        self.text_encoder = SentenceTransformer(text_model_name, device=self.device)
        
        # Projection layer mapping 768-dim LaBSE vectors to 512-dim joint intent space
        self.text_projection = nn.Linear(768, 512).to(self.device)
        self.eval()

    @torch.no_grad()
    def encode_text(self, text_prompt: str) -> torch.Tensor:
        """Encodes text prompt in any language to a normalized vector."""
        raw_embedding = self.text_encoder.encode(
            text_prompt, 
            convert_to_tensor=True, 
            show_progress_bar=False
        ).to(self.device)
        
        projected = self.text_projection(raw_embedding)
        normalized_emb = nn.functional.normalize(projected, p=2, dim=-1)
        return normalized_emb

    @torch.no_grad()
    def encode_multimodal(self, text_prompt: str, image: Image.Image = None) -> torch.Tensor:
        """Fuses text vector with dummy image representation if visual input is provided."""
        text_emb = self.encode_text(text_prompt)
        
        if image is None:
            return text_emb
            
        # Simplified visual feature blending (fusing text and visual signals)
        # In full deployment, CLIP/SigLIP vision transformer outputs are concatenated
        visual_dummy = torch.zeros_like(text_emb)  # Placeholder for image feature alignment
        fused_emb = nn.functional.normalize(text_emb + visual_dummy, p=2, dim=-1)
        return fused_emb
