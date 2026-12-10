"""Petits modèles de référence ; les expériences acceptent aussi une factory."""

import importlib
import importlib.metadata
import inspect
from types import MethodType
import torch
from torch import nn
import torch.nn.functional as F

_MODELS = {}


def _scattering_transfer_signature(module):
    """Explicit semantic adapter for the optional Kymatio dependency."""
    return {
        "version": 1,
        "kymatio": importlib.metadata.version("kymatio"),
        "J": module.J,
        "L": module.L,
        "max_order": module.max_order,
        "shape": module.shape,
        "pre_pad": module.pre_pad,
        "out_type": module.out_type,
    }


def register_model(name, *, modes=("raw", "pair", "multimodal")):
    """Décorateur pour un constructeur nn.Module ; refuse les noms déjà utilisés."""
    if not isinstance(name, str) or not name or ":" in name:
        raise ValueError("Nom de modèle non vide et sans ':' requis")
    modes = frozenset(modes)
    if not modes or not modes <= {"raw", "pair", "multimodal"}:
        raise ValueError("Modes de données invalides")

    def decorate(constructor):
        if name in _MODELS:
            raise ValueError(f"Modèle déjà enregistré : {name}")
        if not callable(constructor):
            raise TypeError("Le constructeur doit être appelable")
        _MODELS[name] = (constructor, modes)
        return constructor

    return decorate


def list_models():
    """Noms enregistrés et modes supportés."""
    return {name: sorted(modes) for name, (_, modes) in sorted(_MODELS.items())}


def _encoder(channels, width):
    return nn.Sequential(
        nn.Conv2d(channels, width, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(width, width * 2, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


class ImageEncoder(nn.Module):
    """
    Encode une image [B, C, H, W] vers un vecteur latent [B, latent_dim].
    """

    def __init__(self, input_shape):
        super().__init__()

        in_channels, H, W = input_shape

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(8, momentum=0.1),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.3),
            nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16, momentum=0.1),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.3),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(32, momentum=0.1),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.4),
        )

        self.to_latent = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32, momentum=0.1),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.4),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32, momentum=0.1),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.4),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32, momentum=0.1),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.4),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32, momentum=0.1),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.5),
        )

        # Détermination automatique de la taille du latent
        self.encoder.eval()
        self.to_latent.eval()

        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, H, W)
            out = self.to_latent(self.encoder(dummy))
            self.output_dim = out.flatten(1).shape[1]

        self.encoder.train()
        self.to_latent.train()

    def transfer_signature(self):
        return {"version": 1, "output_dim": self.output_dim}

    def forward_features(self, x):
        """Cartes spatiales avant flatten, pour les fusions intermodales."""
        return self.to_latent(self.encoder(x))

    def forward(self, x):
        return self.forward_features(x).flatten(1)


@register_model("cnn")
class SimpleCNN(nn.Module):
    """Fusion précoce : un canal radio ou radio/Chandra/masque concaténés."""

    def __init__(self, in_channels=1, num_classes=2, width=16):
        super().__init__()
        self.encoder = _encoder(in_channels, width)
        self.classifier = nn.Linear(width * 2, num_classes)

    def transfer_modules(self):
        return {
            "radio": self.encoder,
            "head": self.classifier,
        }

    def forward(self, x):
        return self.classifier(self.encoder(x))


@register_model("fusion", modes=("pair", "multimodal"))
class FusionCNN(nn.Module):
    """Deux branches ; la branche X est annulée si sa couverture est nulle."""

    def __init__(self, num_classes=2, width=16):
        super().__init__()
        self.radio = _encoder(1, width)
        self.chandra = _encoder(2, width)
        self.classifier = nn.Linear(width * 4 + 1, num_classes)

    def transfer_modules(self):
        return {
            "radio": self.radio,
            "xray": self.chandra,
            "head": self.classifier,
        }

    def forward(self, x):
        raw_features = self.radio(x[:, :1])
        coverage = x[:, 2:3].mean(dim=(2, 3))
        x_features = self.chandra(x[:, 1:3]) * (coverage > 0).to(x.dtype)
        return self.classifier(torch.cat([raw_features, x_features, coverage], dim=1))


@register_model("image_cnn")
class ImageCNN(nn.Module):

    def __init__(
        self,
        input_shape,
        num_classes=2,
        hidden_dim=32,
        classifier_hidden_dim=32,
    ):
        super().__init__()

        self.encoder = ImageEncoder(input_shape)

        self.classifier = nn.Sequential(
            nn.Linear(self.encoder.output_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, classifier_hidden_dim),
            nn.BatchNorm1d(classifier_hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

    def transfer_modules(self):
        return {
            "radio": self.encoder,
            "head": self.classifier,
        }

    def forward(self, x):
        features = self.encoder(x)
        return self.classifier(features)


@register_model("dual_encoder_cnn")
class DualEncoderCNN(nn.Module):
    """Radio seul, X-ray seul, ou fusion radio avec une modalité secondaire."""

    def __init__(
        self,
        input_shape,
        num_classes=2,
        fusion_hidden_dim=64,
        use_mask=True,
        use_coverage=True,
        modality_layout=None,
    ):
        super().__init__()

        in_channels, H, W = input_shape
        if modality_layout is None:
            if in_channels not in (1, 3):
                raise ValueError("DualEncoderCNN attend 1 canal radio ou 3 canaux radio/Chandra/masque")
            modality_layout = [("radio", 1, False)] + ([("xray", 1, True)] if in_channels == 3 else [])
        self.xray_only = list(modality_layout) in ([("xray", 1, True)], [("xray", 1, False)])
        if not self.xray_only and (len(modality_layout) not in (1, 2)
                or list(modality_layout[0]) != ["radio", 1, False]
                or (len(modality_layout) == 2 and modality_layout[1][0] not in {"xray", "legacy", "planck"})):
            raise ValueError("DualEncoderCNN requiert radio puis, éventuellement, xray, legacy ou planck")
        if sum(c * (2 if m else 1) for _, c, m in modality_layout) != in_channels:
            raise ValueError("modality_layout incompatible avec input_shape")
        secondary = modality_layout[0] if self.xray_only else (modality_layout[1] if len(modality_layout) == 2 else None)
        self.secondary_name = secondary[0] if secondary else None
        self.secondary_channels = secondary[1] if secondary else 0
        self.secondary_mask = bool(secondary and secondary[2])
        self.use_chandra = self.secondary_name == "xray"
        self.use_mask = use_mask and self.secondary_mask
        self.use_coverage = use_coverage and self.secondary_name is not None

        # RAW uniquement
        self.radio_encoder = None if self.xray_only else ImageEncoder(input_shape=(1, H, W))

        # Secondary encoder: Chandra or all selected optical bands, with masks.
        chandra_channels = self.secondary_channels * (2 if self.use_mask else 1)

        self.chandra_encoder = (
            ImageEncoder(input_shape=(chandra_channels, H, W))
            if self.use_chandra
            else None
        )
        self.legacy_encoder = (
            ImageEncoder(input_shape=(chandra_channels, H, W))
            if self.secondary_name == "legacy" else None
        )

        self.planck_encoder = (
            ImageEncoder(input_shape=(chandra_channels, H, W))
            if self.secondary_name == "planck" else None
        )
        fusion_dim = self.radio_encoder.output_dim if self.radio_encoder is not None else 0
        if self.secondary_name:
            encoder = self.chandra_encoder if self.use_chandra else (self.planck_encoder if self.secondary_name == "planck" else self.legacy_encoder)
            fusion_dim += encoder.output_dim

        if self.use_coverage:
            fusion_dim += 1

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_hidden_dim),
            nn.BatchNorm1d(fusion_hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.5),
            nn.Linear(fusion_hidden_dim, num_classes),
        )

    def transfer_modules(self):
        return {
            **({"radio": self.radio_encoder} if self.radio_encoder is not None else {}),
            **(
                {"xray": self.chandra_encoder}
                if self.chandra_encoder is not None
                else {}
            ),
            **({"legacy": self.legacy_encoder} if self.legacy_encoder is not None else {}),
            **({"planck": self.planck_encoder} if self.planck_encoder is not None else {}),
            "head": self.classifier,
        }

    def forward(self, x):

        # Radio first, then secondary image planes and their coverage masks.
        radio = x[:, 0:1]
        offset = 0 if self.xray_only else 1
        end = offset + self.secondary_channels
        chandra = x[:, offset:end]
        mask = x[:, end:end + self.secondary_channels] if self.secondary_mask else None

        # -------------------------
        # Radio encoder
        # -------------------------
        radio_features = self.radio_encoder(radio) if self.radio_encoder is not None else None
        if self.secondary_name is None:
            return self.classifier(radio_features)

        # -------------------------
        # Secondary encoder (Chandra or LEGACY)
        # -------------------------
        if self.use_mask:
            chandra_input = torch.cat(
                [chandra, mask],
                dim=1,
            )
        else:
            chandra_input = chandra

        encoder = self.chandra_encoder if self.use_chandra else (self.planck_encoder if self.secondary_name == "planck" else self.legacy_encoder)
        chandra_features = encoder(chandra_input)

        # Mean coverage over secondary bands.
        coverage = mask.mean(dim=(1, 2, 3))[:, None] if mask is not None else x.new_ones((len(x), 1))

        # Missing secondary modality contributes no features.
        has_chandra = (coverage > 0).to(chandra_features.dtype)

        chandra_features = chandra_features * has_chandra

        # -------------------------
        # Fusion
        # -------------------------
        features = ([radio_features] if radio_features is not None else []) + [chandra_features]

        if self.use_coverage:
            features.append(coverage)

        features = torch.cat(features, dim=1)

        return self.classifier(features)


class SEBlock(nn.Module):
    """Attention par canal (squeeze-and-excitation), comme dans dcreclass."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, max(1, channels // reduction), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(1, channels // reduction), channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def transfer_signature(self):
        return {"version": 1}

    def forward(self, x):
        return x * self.fc(self.pool(x))


class DualSSNEncoder(nn.Module):
    """Latent image + scattering de DualSSN, calculé depuis [B, C, H, W].

    Le scattering fixe est appliqué séparément à chaque canal, puis les axes
    canal/coefficient sont fusionnés avant les convolutions apprenables.
    """

    def __init__(self, input_shape, hidden_dim2=16, J=2, L=8, max_order=2):
        super().__init__()
        if isinstance(J, bool) or not isinstance(J, int) or J not in (1, 2, 3, 4):
            raise ValueError("J doit être 1, 2, 3 ou 4")
        if isinstance(L, bool) or not isinstance(L, int) or L < 1:
            raise ValueError("L doit être un entier positif")
        if isinstance(max_order, bool) or max_order not in (1, 2):
            raise ValueError("max_order doit être 1 ou 2")
        if not isinstance(hidden_dim2, int) or hidden_dim2 < 1:
            raise ValueError("hidden_dim2 doit être un entier positif")
        channels, height, width = input_shape
        if channels < 1 or min(height, width) < 2**J:
            raise ValueError("input_shape requiert C >= 1 et H, W >= 2**J")
        try:
            from kymatio.torch import Scattering2D
        except ImportError as error:
            raise ImportError(
                "DualSSN nécessite kymatio : pip install 'clusterprep[scattering]'"
            ) from error
        self.input_shape = tuple(input_shape)
        self.scattering = Scattering2D(
            J=J, shape=(height, width), L=L, max_order=max_order
        )
        # Explicit adapter for this external module's forward semantics.
        self.scattering.transfer_signature = MethodType(
            _scattering_transfer_signature, self.scattering
        )

        def block(in_ch, out_ch, kernel=3, stride=1, dropout=0.2):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=kernel // 2),
                nn.BatchNorm2d(out_ch),
                nn.LeakyReLU(0.2),
                nn.Dropout2d(dropout),
            )

        self.cnn_encoder = nn.Sequential(
            block(channels, 8, kernel=5),
            block(8, 16),
            nn.MaxPool2d(2),
            block(16, 32, kernel=5, dropout=0.3),
        )
        self.conv_to_latent_img = nn.Sequential(
            *[block(32, 32, stride=2, dropout=0.4 if i == 3 else 0.3) for i in range(4)]
        )
        from kymatio.torch import Scattering2D

        temporary_scattering = Scattering2D(
            J=J,
            shape=(height, width),
            L=L,
            max_order=max_order,
        )
        with torch.no_grad():
            dummy = torch.zeros(
                1,
                channels,
                height,
                width,
            )
            scat = temporary_scattering(dummy).flatten(1, 2)
        self.scattering_shape = (channels, scat.shape[1] // channels, *scat.shape[-2:])
        scat_channels = scat.shape[1]
        del temporary_scattering
        scat_blocks = [
            block(
                scat_channels,
                hidden_dim2,
            ),
            SEBlock(hidden_dim2),
        ]
        for i in range(5 - J):
            scat_blocks.extend(
                [
                    block(hidden_dim2, hidden_dim2, dropout=0.2 + i * 0.1),
                    SEBlock(hidden_dim2),
                    block(hidden_dim2, hidden_dim2, stride=2, dropout=0.2 + i * 0.1),
                    SEBlock(hidden_dim2),
                ]
            )
        self.conv_to_latent_scat = nn.Sequential(*scat_blocks)
        # Aucun compteur ni statistique BatchNorm modifié à la construction.
        self.eval()
        with torch.no_grad():
            img_features = self.conv_to_latent_img(self.cnn_encoder(dummy))
            scat_features = self.conv_to_latent_scat(scat)
            self.output_dim = img_features.numel() + scat_features.numel()
        self.train()

    def transfer_signature(self):
        return {
            "version": 1,
            "input_shape": self.input_shape,
            "scattering_shape": self.scattering_shape,
            "output_dim": self.output_dim,
        }

    def forward(self, x, scattering):
        if x.ndim != 4 or tuple(x.shape[1:]) != self.input_shape:
            raise ValueError(f"DualSSN attend [B, {self.input_shape}]")
        # branche CNN classique
        img = self.conv_to_latent_img(self.cnn_encoder(x)).flatten(1)
        # scattering déjà calculé :
        #
        # [B,C,K,Hs,Ws]
        #       ↓
        # [B,C*K,Hs,Ws]
        if (
            scattering.ndim != 5
            or scattering.shape[0] != x.shape[0]
            or tuple(scattering.shape[1:]) != self.scattering_shape
        ):
            raise ValueError("Scattering attendu sous forme [B,C,K,Hs,Ws]")
        scat = scattering.flatten(1, 2)
        scat = self.conv_to_latent_scat(scat).flatten(1)
        return torch.cat(
            [img, scat],
            dim=1,
        )


@register_model("dual_ssn")
class DualSSN(nn.Module):
    """Encodeur image/scattering multicanal, avec option X-ray seul en ligne."""

    uses_precomputed_scattering = True

    def __init__(
        self,
        input_shape,
        num_classes=2,
        hidden_dim1=32,
        hidden_dim2=16,
        classifier_hidden_dim=32,
        dropout_rate=0.5,
        J=2,
        L=8,
        max_order=2,
        xray_only=False,
    ):
        super().__init__()

        self.xray_only = xray_only
        self.uses_precomputed_scattering = not xray_only
        self.scattering_config = {
            "J": J,
            "L": L,
            "max_order": max_order,
        }

        self.encoder = DualSSNEncoder(
            input_shape,
            hidden_dim2,
            J,
            L,
            max_order,
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.encoder.output_dim, hidden_dim1),
            nn.BatchNorm1d(hidden_dim1),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim1, classifier_hidden_dim),
            nn.BatchNorm1d(classifier_hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout_rate),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

    def transfer_modules(self):
        return {
            "xray" if self.xray_only else "radio": self.encoder,
            "head": self.classifier,
        }

    def forward(self, x, scattering=None):
        if scattering is None and self.xray_only:
            scattering = self.encoder.scattering(x.contiguous())
        return self.classifier(self.encoder(x, scattering))


@register_model("dual_encoder_ssn")
class DualEncoderSSN(nn.Module):
    """Deux encodeurs DualSSN indépendants, fusionnés comme DualEncoderCNN.

    En raw, seul l'encodeur radio est construit. Sinon, le latent Chandra
    (image et scattering) est annulé lorsque la couverture est nulle.
    """

    uses_precomputed_scattering = True

    def __init__(
        self,
        input_shape,
        num_classes=2,
        fusion_hidden_dim=64,
        hidden_dim2=16,
        use_mask=True,
        use_coverage=True,
        dropout_rate=0.5,
        J=2,
        L=8,
        max_order=2,
        modality_layout=None,
    ):
        super().__init__()
        self.scattering_config = {
            "J": J,
            "L": L,
            "max_order": max_order,
        }
        self.xray_only = modality_layout is not None
        if self.xray_only and list(modality_layout) not in ([("xray", 1, True)], [("xray", 1, False)]):
            raise ValueError("DualEncoderSSN explicit layout requires xray only")
        self.uses_precomputed_scattering = not self.xray_only
        self.xray_mask = bool(self.xray_only and modality_layout[0][2])
        channels, height, width = input_shape
        if self.xray_only and channels != 1 + int(self.xray_mask):
            raise ValueError("modality_layout incompatible avec input_shape")
        if not self.xray_only and channels not in (1, 3):
            raise ValueError(
                "DualEncoderSSN attend 1 canal (raw) ou 3 canaux (radio/Chandra/masque)"
            )
        self.input_shape = tuple(input_shape)
        self.use_chandra = self.xray_only or channels == 3
        use_mask = use_mask and (self.xray_mask or not self.xray_only)
        self.use_mask = use_mask
        self.use_coverage = use_coverage and self.use_chandra
        self.radio_encoder = None if self.xray_only else DualSSNEncoder(
            (1, height, width), hidden_dim2, J, L, max_order
        )
        self.chandra_encoder = (
            DualSSNEncoder(
                (2 if use_mask else 1, height, width), hidden_dim2, J, L, max_order
            )
            if self.use_chandra
            else None
        )
        fusion_dim = self.radio_encoder.output_dim if self.radio_encoder is not None else 0
        if self.use_chandra:
            fusion_dim += self.chandra_encoder.output_dim
        fusion_dim += int(self.use_coverage)
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_hidden_dim),
            nn.BatchNorm1d(fusion_hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_hidden_dim, num_classes),
        )

    def transfer_modules(self):
        return {
            **({"radio": self.radio_encoder} if self.radio_encoder is not None else {}),
            **(
                {"xray": self.chandra_encoder}
                if self.chandra_encoder is not None
                else {}
            ),
            "head": self.classifier,
        }

    def forward(self, x, scattering=None):

        if x.ndim != 4 or tuple(x.shape[1:]) != self.input_shape:
            raise ValueError(f"DualEncoderSSN attend [B, {self.input_shape}]")

        if self.xray_only:
            image = x if self.use_mask else x[:, :1]
            if scattering is None:
                scattering = self.chandra_encoder.scattering(image.contiguous())
            elif not self.use_mask:
                scattering = scattering[:, :1]
            latent = self.chandra_encoder(image, scattering)
            coverage = x[:, 1:2].mean(dim=(2, 3)) if self.xray_mask else x.new_ones((len(x), 1))
            latent = latent * (coverage > 0).to(latent.dtype)
            features = [latent, coverage] if self.use_coverage else [latent]
            return self.classifier(torch.cat(features, dim=1))

        # scattering :
        # [B,C,K,Hs,Ws]

        radio_scattering = scattering[:, 0:1]

        features = [
            self.radio_encoder(
                x[:, :1],
                radio_scattering,
            )
        ]

        if self.use_chandra:

            coverage = x[:, 2:3].mean(dim=(2, 3))

            if self.use_mask:
                chandra = x[:, 1:3]
                chandra_scattering = scattering[:, 1:3]

            else:
                chandra = x[:, 1:2]
                chandra_scattering = scattering[:, 1:2]

            chandra_features = self.chandra_encoder(
                chandra,
                chandra_scattering,
            )

            chandra_features = chandra_features * (coverage > 0).to(
                chandra_features.dtype
            )

            features.append(chandra_features)

            if self.use_coverage:
                features.append(coverage)

        return self.classifier(torch.cat(features, dim=1))


@register_model("spatial_difference_fusion", modes=("pair", "multimodal"))
class SpatialDifferenceFusion(nn.Module):
    """Dual CNN à fusion spatiale radio/CHANDRA, compatible avec la pipeline.

    Entrée : x [B, 3, H, W] = [radio, CHANDRA, masque CHANDRA].
    Sortie : logits [B, num_classes] (pas de sigmoid).

    Les deux ImageEncoder ont la même structure et les mêmes clés de
    paramètres que DualEncoderCNN, pour permettre le transfer learning.
    """

    def __init__(
        self,
        input_shape,
        num_classes=2,
        fusion_hidden_dim=64,
        use_mask=True,
        use_coverage=True,
        dropout_rate=0.3,
    ):
        super().__init__()
        channels, height, width = input_shape
        if channels != 3:
            raise ValueError(
                "SpatialDifferenceFusion attend 3 canaux : radio, CHANDRA, masque"
            )
        self.input_shape = tuple(input_shape)
        self.use_mask = use_mask
        self.use_coverage = use_coverage

        self.radio_encoder = ImageEncoder((1, height, width))
        self.chandra_encoder = ImageEncoder((2 if use_mask else 1, height, width))

        # ImageEncoder.to_latent produit des cartes à 32 canaux.
        # Ces projections apprennent un espace commun pour les deux modalités.
        feature_channels = 32
        self.radio_proj = nn.Conv2d(feature_channels, fusion_hidden_dim, 1)
        self.xray_proj = nn.Conv2d(feature_channels, fusion_hidden_dim, 1)

        self.fusion = nn.Sequential(
            nn.Conv2d(4 * fusion_hidden_dim, fusion_hidden_dim, 3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(fusion_hidden_dim, fusion_hidden_dim, 3, padding=1),
            nn.LeakyReLU(0.2),
        )

        classifier_dim = 2 * fusion_hidden_dim + int(use_coverage)
        self.classifier = nn.Sequential(
            nn.Linear(classifier_dim, fusion_hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_hidden_dim, num_classes),
        )

    def transfer_modules(self):
        return {
            "radio": self.radio_encoder,
            "xray": self.chandra_encoder,
            "head": self.classifier,
        }

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != self.input_shape:
            raise ValueError(f"Entrée attendue : [B, {self.input_shape}]")

        radio = x[:, 0:1]
        chandra = x[:, 1:2]
        mask = x[:, 2:3].clamp(0, 1)
        coverage = mask.mean(dim=(2, 3))  # [B, 1]

        r = self.radio_proj(self.radio_encoder.forward_features(radio))
        xray_input = x[:, 1:3] if self.use_mask else chandra
        xr = self.xray_proj(self.chandra_encoder.forward_features(xray_input))

        # Couverture fractionnelle par cellule du feature map.
        m = F.adaptive_avg_pool2d(mask, r.shape[-2:]).to(r.dtype)
        valid = (m > 0).to(r.dtype)
        xr = xr * valid

        # Interactions radio-X-ray seulement dans les zones observées.
        combined = torch.cat(
            [r * m, xr * m, torch.abs(r - xr) * m, (r * xr) * m],
            dim=1,
        )
        fused = self.fusion(combined)

        # Pooling masqué : pas de signal joint sur des pixels non couverts.
        denom = m.sum(dim=(2, 3)).clamp_min(1e-6)
        joint_vector = (fused * m).sum(dim=(2, 3)) / denom
        radio_vector = r.mean(dim=(2, 3))

        features = [radio_vector, joint_vector]
        if self.use_coverage:
            features.append(coverage)
        return self.classifier(torch.cat(features, dim=1))


@register_model("spatial_difference_early_fusion", modes=("pair", "multimodal"))
class SpatialDifferenceEarlyFusion(nn.Module):
    """
    Dual Encoder CNN avec fusion spatiale intermédiaire (16x16).

    Input:
        [B, 3, H, W] : radio, CHANDRA, masque

    Output:
        [B, num_classes] : logits

    Compatible avec le transfert des ImageEncoder
    de DualEncoderCNN.
    """

    def __init__(
        self,
        input_shape,
        num_classes=2,
        fusion_hidden_dim=64,
        use_mask=True,
        use_coverage=True,
        dropout_rate=0.3,
    ):
        super().__init__()

        channels, height, width = input_shape
        if channels != 3:
            raise ValueError("Entrée attendue : radio, CHANDRA, mask")

        self.input_shape = tuple(input_shape)
        self.use_mask = use_mask
        self.use_coverage = use_coverage

        # Encodeurs identiques à DualEncoderCNN
        self.radio_encoder = ImageEncoder((1, height, width))
        self.chandra_encoder = ImageEncoder((2 if use_mask else 1, height, width))

        # Point de fusion après deux blocs de to_latent :
        # pour 128x128, features de taille 16x16.
        self.split_idx = 8

        feature_channels = 32
        hidden = fusion_hidden_dim

        self.radio_proj = nn.Conv2d(feature_channels, hidden, 1)
        self.xray_proj = nn.Conv2d(feature_channels, hidden, 1)

        # Fusion des cartes à 16x16
        self.fusion = nn.Sequential(
            nn.Conv2d(4 * hidden, hidden, 3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.LeakyReLU(0.2),
        )

        # Réduction spatiale de la branche fusion :
        # 16x16 -> 8x8 -> 4x4
        self.fusion_deep = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
        )

        # Trois représentations :
        # radio profonde, X-ray profonde, fusion profonde
        self.radio_final_proj = nn.Conv2d(32, hidden, 1)
        self.xray_final_proj = nn.Conv2d(32, hidden, 1)

        classifier_dim = 3 * hidden + int(use_coverage)

        self.classifier = nn.Sequential(
            nn.Linear(classifier_dim, hidden),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden, num_classes),
        )

    def transfer_modules(self):
        return {
            "radio": self.radio_encoder,
            "xray": self.chandra_encoder,
            "head": self.classifier,
        }

    def _early_features(self, encoder, x):
        """Extraction jusqu'à 16x16 pour une entrée 128x128."""
        x = encoder.encoder(x)
        x = encoder.to_latent[: self.split_idx](x)
        return x

    def _deep_features(self, encoder, features):
        """Extraction de 16x16 jusqu'à 4x4."""
        return encoder.to_latent[self.split_idx :](features)

    @staticmethod
    def _masked_pool(features, mask):
        """Moyenne spatiale pondérée par la couverture."""
        denominator = mask.sum(dim=(2, 3)).clamp_min(1e-6)
        return (features * mask).sum(dim=(2, 3)) / denominator

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != self.input_shape:
            raise ValueError(f"Entrée attendue : [B, {self.input_shape}]")

        radio = x[:, 0:1]
        chandra = x[:, 1:2]
        mask = x[:, 2:3].clamp(0, 1)

        coverage = mask.mean(dim=(2, 3))

        xray_input = torch.cat([chandra, mask], dim=1) if self.use_mask else chandra

        # ------------------------------------------
        # 1. Extraction intermédiaire (16x16)
        # ------------------------------------------
        radio_mid = self._early_features(self.radio_encoder, radio)
        xray_mid = self._early_features(self.chandra_encoder, xray_input)

        # ------------------------------------------
        # 2. Fusion spatiale à 16x16
        # ------------------------------------------
        r = self.radio_proj(radio_mid)
        xr = self.xray_proj(xray_mid)

        m = F.adaptive_avg_pool2d(mask, r.shape[-2:]).to(r.dtype)

        valid = (m > 0).to(r.dtype)
        xr = xr * valid

        combined = torch.cat(
            [
                r * m,
                xr * m,
                torch.abs(r - xr) * m,
                (r * xr) * m,
            ],
            dim=1,
        )

        fused = self.fusion(combined)

        # ------------------------------------------
        # 3. Extraction profonde (4x4)
        # ------------------------------------------
        # Branche fusionnée
        fused = self.fusion_deep(fused * m)

        # Branches indépendantes pré-entraînées
        radio_deep = self._deep_features(self.radio_encoder, radio_mid)
        xray_deep = self._deep_features(self.chandra_encoder, xray_mid)

        # Projections dans un espace commun
        radio_deep = self.radio_final_proj(radio_deep)
        xray_deep = self.xray_final_proj(xray_deep)

        # ------------------------------------------
        # 4. Pooling
        # ------------------------------------------
        m_deep = F.adaptive_avg_pool2d(mask, fused.shape[-2:]).to(fused.dtype)

        radio_vector = radio_deep.mean(dim=(2, 3))

        xray_vector = self._masked_pool(xray_deep, m_deep)

        joint_vector = self._masked_pool(fused, m_deep)

        # ------------------------------------------
        # 5. Classification
        # ------------------------------------------
        features = [
            radio_vector,
            xray_vector,
            joint_vector,
        ]

        if self.use_coverage:
            features.append(coverage)

        return self.classifier(torch.cat(features, dim=1))


def _list_models_with_scattering():
    """Noms de modèles utilisant le scattering, pour avertir sur mixup."""
    return [
        name
        for name, (constructor, _) in _MODELS.items()
        if getattr(constructor, "uses_precomputed_scattering", False)
    ]


_TASK_OUTPUT_NAMES = {"de_nde": ("DE", "NDE"), "rr_rh": ("RR", "RH"), "rr_binary": ("non_RR", "RR"), "rh_binary": ("non_RH", "RH")}


def output_names_for_task(task):
    if task not in _TASK_OUTPUT_NAMES:
        raise ValueError(f"Tâche inconnue : {task}")
    return _TASK_OUTPUT_NAMES[task]


def task_for_output_names(names):
    """Recover legacy task metadata only from an unambiguous set of labels."""
    if isinstance(names, (list, tuple)) and all(isinstance(n, str) for n in names):
        matches = [
            task
            for task, outputs in _TASK_OUTPUT_NAMES.items()
            if len(names) == len(outputs) and set(names) == set(outputs)
        ]
        if len(matches) == 1:
            return matches[0]
    raise ValueError(
        "Missing source task and unrecognized class_names; provide source.config_path with an explicit task"
    )


@register_model("multi_encoder_cnn")
class MultiEncoderCNN(nn.Module):
    """N ImageEncoders indépendants, fusion tardive et couvertures par modalité.

    modality_layout: [(name, image_channels, has_mask), ...]
    Ordre des canaux de x pour chaque modalité : images puis masques.
    Exemple : radio(1), legacy(3+3), xray(1+1) => 9 canaux.
    """

    def __init__(
        self,
        input_shape,
        modality_layout,
        num_classes=2,
        fusion_hidden_dim=64,
        use_mask=True,
        use_coverage=True,
        dropout_rate=0.5,
    ):
        super().__init__()
        if len(input_shape) != 3:
            raise ValueError("input_shape doit être (C, H, W)")
        if not modality_layout:
            raise ValueError("Au moins une modalité est nécessaire")
        self.input_shape = tuple(input_shape)
        self.modality_layout = [tuple(item) for item in modality_layout]
        self.use_mask = bool(use_mask)
        self.use_coverage = bool(use_coverage)
        names = [item[0] for item in self.modality_layout]
        if len(names) != len(set(names)) or any(not isinstance(n, str) or not n for n in names):
            raise ValueError("Les noms des modalités doivent être uniques et non vides")
        for item in self.modality_layout:
            if (len(item) != 3 or not isinstance(item[1], int)
                    or isinstance(item[1], bool) or item[1] < 1
                    or not isinstance(item[2], bool)):
                raise ValueError(f"Entrée de modality_layout invalide : {item}")
        expected_channels = sum(count * (2 if masked else 1)
                                for _, count, masked in self.modality_layout)
        if expected_channels != input_shape[0]:
            raise ValueError(
                f"modality_layout décrit {expected_channels} canaux, "
                f"mais input_shape en annonce {input_shape[0]}"
            )

        _, height, width = input_shape
        self.encoders = nn.ModuleDict({
            name: ImageEncoder((count * (1 + int(masked and self.use_mask)), height, width))
            for name, count, masked in self.modality_layout
        })
        latent_dim = sum(encoder.output_dim for encoder in self.encoders.values())
        coverage_dim = len(self.modality_layout) if self.use_coverage else 0
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim + coverage_dim, fusion_hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_hidden_dim, num_classes),
        )

    def transfer_modules(self):
        return {**dict(self.encoders.items()), "head": self.classifier}

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != self.input_shape:
            raise ValueError(f"Entrée attendue : [B, {self.input_shape}]")
        features = []
        coverages = []
        offset = 0
        for name, count, has_mask in self.modality_layout:
            images = x[:, offset:offset + count]
            offset += count
            if has_mask:
                masks = x[:, offset:offset + count].clamp(0, 1)
                offset += count
                # Un canal de masque par bande, même pour LEGACY RGB.
                coverage = masks.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
                # Les pixels non observés n'apportent pas de signal image.
                images = images * masks
                encoder_input = (torch.cat([images, masks], dim=1)
                                 if self.use_mask else images)
            else:
                coverage = x.new_ones((x.shape[0], 1))
                encoder_input = images
            encoded = self.encoders[name](encoder_input)
            # Évite que le biais des CNN produise un signal sur une modalité absente.
            encoded = encoded * (coverage > 0).to(encoded.dtype)
            features.append(encoded)
            if self.use_coverage:
                coverages.append(coverage)
        return self.classifier(torch.cat(features + coverages, dim=1))


def build_model(config, num_classes, input_shape=None):
    """Construit un modèle enregistré ou importable via 'module:Constructeur'.

    Les arguments explicitement déclarés input_shape, in_channels, num_classes
    et width sont injectés. Les autres proviennent de config.model_params.
    """
    name = config.model
    if name in _MODELS:
        constructor, modes = _MODELS[name]
        if config.mode not in modes:
            raise ValueError(
                f"{name} ne supporte pas le mode {config.mode} ; modes : {sorted(modes)}"
            )
    elif ":" in name:
        module, attribute = name.split(":", 1)
        try:
            constructor = getattr(importlib.import_module(module), attribute)
        except (ImportError, AttributeError) as error:
            raise ValueError(f"Impossible d'importer le modèle {name}") from error
    else:
        raise ValueError(
            f"Modèle inconnu : {name}. Disponibles : {', '.join(list_models())}. "
            "Ou utiliser module:Constructeur."
        )
    modalities = getattr(config, "modalities", None)
    from .modalities import channel_count, layout
    xray_ssn = modalities == ["xray"] and name in {"dual_ssn", "dual_encoder_ssn"}
    if modalities is not None and not xray_ssn and name not in {"cnn", "image_cnn", "multi_encoder_cnn", "dual_encoder_cnn"}:
        raise ValueError("Explicit modalities require cnn, image_cnn, dual_encoder_cnn or multi_encoder_cnn; SSN models support xray only")
    channels = (channel_count(modalities, config.legacy, config.include_masks) if modalities is not None
                else (1 if config.mode == "raw" else 3))
    expected_shape = (channels, config.size, config.size)
    if input_shape is not None and tuple(input_shape) != expected_shape:
        raise ValueError(
            f"input_shape doit correspondre aux données : {expected_shape}"
        )
    parameters = dict(getattr(config, "model_params", {}))
    if {"input_shape", "in_channels", "num_classes"} & parameters.keys():
        raise ValueError(
            "input_shape, in_channels et num_classes sont déduits des données"
        )
    if name == "multi_encoder_cnn":
        if modalities is None:
            raise ValueError("multi_encoder_cnn requires explicit modalities")
        parameters["modality_layout"] = layout(modalities, config.legacy, config.include_masks)
    if xray_ssn and name == "dual_ssn":
        parameters["xray_only"] = True
    if name in {"dual_encoder_cnn", "dual_encoder_ssn"} and modalities is not None:
        parameters["modality_layout"] = layout(modalities, config.legacy, config.include_masks)
    signature = inspect.signature(constructor)
    automatic = {
        "input_shape": expected_shape,
        "in_channels": expected_shape[0],
        "num_classes": num_classes,
        "width": config.width,
    }
    for key, value in automatic.items():
        if key in signature.parameters:
            parameters.setdefault(key, value)
    try:
        signature.bind(**parameters)
    except TypeError as error:
        raise ValueError(f"Paramètres invalides pour {name} : {error}") from error
    model = constructor(**parameters)
    if not isinstance(model, nn.Module):
        raise TypeError(f"{name} doit construire un torch.nn.Module")
    return model
