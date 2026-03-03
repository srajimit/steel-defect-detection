import torch
import torch.nn as nn

class DefectClassifier(nn.Module):
    def __init__(self, model_type='dinov2_vits14', num_classes=6):
        super(DefectClassifier, self).__init__()
        
        # Industry-grade: Support both the shorthand and full name
        if 'dinov2' in model_type:
            # We use the specific name from your config: dinov2_vits14
            self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
            self.embed_dim = 384 
        elif 'resnet' in model_type:
            resnet = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', pretrained=True)
            self.embed_dim = resnet.fc.in_features
            self.backbone = nn.Sequential(*list(resnet.children())[:-1]) 
        else:
            raise ValueError(f"Model type {model_type} not recognized!")
            
        # Freeze backbone parameters
        for param in self.backbone.parameters():
            param.requires_grad = False

        # This must be named .head to match your optimizer call in train.py
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # Features come from the backbone
        features = self.backbone(x)
        # Prediction comes from the head
        logits = self.head(features)
        return logits

def get_model(model_name='dinov2_vits14', num_classes=6):
    return DefectClassifier(model_type=model_name, num_classes=num_classes)