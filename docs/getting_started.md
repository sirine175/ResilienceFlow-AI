# Guide de lancement - ResilienceFlow AI

## 1. Prerequis

- Python 3.11
- Docker Desktop
- Docker Compose
- Git

## 2. Environnement Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock.txt
```

## 3. Demarrage Docker

```powershell
docker compose up -d --build
docker compose ps
```

## 4. Endpoints disponibles

| Endpoint | URL |
|---|---|
| Auth Service | http://127.0.0.1:8001/ |
| Health Check | http://127.0.0.1:8001/health |
| Service Info | http://127.0.0.1:8001/info |
| Swagger UI | http://127.0.0.1:8001/docs |

## 5. Tests automatiques

```powershell
python -m pytest tests/test_common_service.py -v
```

## 6. Consultation des logs

```powershell
docker compose logs -f auth
```

## 7. Arret de l'infrastructure

```powershell
docker compose down
```

## 8. Etat de realisation

K01 : cadrage et conception realises.

K02 : environnement technique, gabarit FastAPI,
conteneurisation et tests du service Auth.

Les cinq autres microservices et leurs communications
seront implementes pendant K03.

Les metriques Prometheus seront ajoutees pendant K04.
