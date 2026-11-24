# Résultats STT (étape 3 / WP2)

24 audios de test × 5 conditions × 3 variantes. WER global = Σ erreurs / Σ mots.

## WER global (%) par variante et niveau de bruit

| Variante | propre | snr20 | snr10 | snr5 | snr0 |
|---|---|---|---|---|---|
| whisper-base+prompt | 9.8 | 16.7 | 41.9 | 87.4 | 133.3 |
| whisper-small | 6.9 | 8.5 | 31.7 | 67.5 | 96.3 |
| whisper-small+prompt | 4.1 | 6.5 | 19.5 | 44.7 | 82.5 |

## Audio propre : mots du domaine, confiance, latence

| Variante | Mots difficiles corrects | Confiance moyenne | Latence moyenne (s) | Temps réel (latence / durée) |
|---|---|---|---|---|
| whisper-base+prompt | 69 % | 0.83 | 5.21 | 1.32 |
| whisper-small | 62 % | 0.91 | 4.17 | 1.07 |
| whisper-small+prompt | 72 % | 0.91 | 4.49 | 1.15 |

## La confiance prédit-elle les erreurs ?

Corrélation de Spearman entre confiance et WER (attendu : négative).

| Variante | Spearman ρ(confiance, WER) |
|---|---|
| whisper-base+prompt | -0.81 |
| whisper-small | -0.86 |
| whisper-small+prompt | -0.79 |

## Contrôle qualité audio (avant STT)

| Condition | SNR estimé moyen (dB) | ok | dégradé | inexploitable | WER moyen (%) |
|---|---|---|---|---|---|
| propre | 60.0 | 24 | 0 | 0 | 10.3 |
| snr20 | 21.5 | 24 | 0 | 0 | 18.7 |
| snr10 | 11.6 | 0 | 24 | 0 | 45.9 |
| snr5 | 6.6 | 0 | 24 | 0 | 94.9 |
| snr0 | 1.7 | 0 | 0 | 24 | 141.1 |

## Exemples d'erreurs (audio propre)

- **whisper-base+prompt / A11** (WER 0.46) — réf. : « J'aimerais faire une hémoglobine glyquée et une glycémie à jeun. » → « J'aimerais faire une émoglobine gliquée et une glissé miageant. »
- **whisper-base+prompt / A20** (WER 0.44) — réf. : « Faut-il être à jeun pour une échographie abdominale ? » → « Faut-t-il être agent pour une écaugraphie abdominale ? »
- **whisper-small / A20** (WER 0.33) — réf. : « Faut-il être à jeun pour une échographie abdominale ? » → « Faut-il être agent pour une échographie abdominal ? »
- **whisper-base+prompt / A03** (WER 0.30) — réf. : « Mon médecin m'a prescrit une fibroscopie œso-gastro-duodénale. » → « Mon médecin m'a prescrit une fibroscopie et zogastrodio-dénal. »
- **whisper-small+prompt / A03** (WER 0.30) — réf. : « Mon médecin m'a prescrit une fibroscopie œso-gastro-duodénale. » → « Mon médecin m'a prescrit une fibroscopie isogastrodiodénale. »
- **whisper-small / A03** (WER 0.30) — réf. : « Mon médecin m'a prescrit une fibroscopie œso-gastro-duodénale. » → « Mon médecin m'a prescrit une fibroscopie isogastrodiodénale. »
- **whisper-base+prompt / A15** (WER 0.27) — réf. : « Je dois annuler mon rendez-vous de jeudi chez le cardiologue. » → « Je dois annuler mon rendez-vous de jeudi chez le cardiologue. C'est ça ? »
- **whisper-small / A11** (WER 0.27) — réf. : « J'aimerais faire une hémoglobine glyquée et une glycémie à jeun. » → « J'aimerais faire une hemoglobine bliquée et une glycémie à gens. »
