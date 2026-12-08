# K03 - Distributed Banking Microservices

## Implementation

- Six FastAPI microservices deployed with Docker Compose.
- Shared SQLite database with persistent Docker volume.
- Synthetic customers, accounts and transactions.
- HTTP communication between microservices.
- Atomic payments and transfers.
- Simulated customer verification and notifications.
- Versioned dependency graph: 7 nodes and 12 edges.

## Database initialization

docker compose build auth
docker compose run --rm --no-deps auth python -m services.common.database
docker compose up -d --no-build

## Validation

- Six health checks successful.
- Payment and transfer operations validated.
- Account balances verified.
- 16 automated tests passed.

## Resolved incident

Auth was unavailable inside the Docker network.
An existing local Python process was suspected
of occupying port 8001.
Starting the Auth container restored communication.

## Limitations

This is a simulated banking infrastructure.
Authentication is not production-grade.
Integration tests modify synthetic account balances.
Prometheus monitoring will be implemented in K04.
