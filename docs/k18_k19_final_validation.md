# K18-K19 - Validation finale

## Supervision temps reel

- Six microservices surveilles via Prometheus.
- Parite des 113 caracteristiques : PASS.
- Inference des modeles et actualisation du dashboard : PASS.
- Anomalie Account observee a 45 secondes.
- Cause probable identifiee : account.
- Services affectes : payment, transfer.
- Priorite : P1 (87.69/100).
- Reinitialisation de la faute : PASS.

## Recuperation apres reinitialisation

| Instant | Account erreurs (%) | Payment erreurs (%) | Transfer erreurs (%) |
|---|---:|---:|---:|
| Incident +60 s | 100 | 100 | 89.66 |
| Recovery +15 s | 68.57 | 71.43 | 84.21 |
| Recovery +30 s | 26.98 | 28.57 | 41.67 |
| Recovery +45 s | 8.09 | 8.16 | 19.23 |

La diminution des erreurs est observee.
Le retour complet a zero n'est pas confirme par ces mesures.

## Tests automatises

16 tests reussis, aucun echec.

## Limites

- Des alertes supplementaires sont observees.
- Certaines predictions sont indisponibles selon la qualite des mesures.
- Les interventions restent soumises a validation humaine.
- Les donnees et modeles generes restent stockes localement.
