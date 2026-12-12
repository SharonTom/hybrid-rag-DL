# Hybrid RAG --- Qdrant Installation and Infrastructure Setup

This guide records the PowerShell commands for installing the Qdrant
Python client, checking Docker, configuring Qdrant with Docker Compose,
and testing its REST API.

**Project root**

``` powershell
A:\IITB AIDS\SEM-2\Deep Learning & GenAI\New Project\hybrid-rag
```

Run commands from this directory unless otherwise stated.

## 1. Install the Qdrant Python client

The plain command `uv add qdrant-client` initially failed because of
package-index resolution involving the PyTorch CPU index.

Use:

``` powershell
uv add qdrant-client --index pypi=https://pypi.org/simple --index-strategy unsafe-best-match
```

This installed `qdrant-client` 1.20.0.

`unsafe-best-match` allows `uv` to consider packages from multiple
configured indexes. Use it only when the indexes are trusted.

## 2. Verify Python dependencies

Use `importlib.metadata` to retrieve the Qdrant package version:

``` powershell
uv run --active python -c "from importlib.metadata import version; import pydantic, urllib3, torch; print('Qdrant:', version('qdrant-client')); print('Pydantic:', pydantic.__version__); print('urllib3:', urllib3.__version__); print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Check dependency consistency:

``` powershell
uv pip check
```

Expected: Qdrant client 1.20.0, Pydantic 2.x, the existing PyTorch CPU
build, and no broken requirements.

## 3. Verify Docker

``` powershell
docker --version
docker compose version
docker ps
```

Versions reported during setup:

-   Docker Engine: 29.10.1
-   Docker Compose: v5.8.1

## 4. Inspect the temporary Qdrant container

A temporary container named `dreamy_ellis` was found running from
`qdrant/qdrant:latest`.

Check its port mappings:

``` powershell
docker port dreamy_ellis
```

Check its mounts:

``` powershell
docker inspect --format '{{json .Mounts}}' dreamy_ellis
```

Check logs:

``` powershell
docker logs --tail 30 dreamy_ellis
```

Test Windows host access:

``` powershell
Invoke-RestMethod http://localhost:6333
```

The temporary container had no host port mappings and no mounted
volumes. Its logs warned that data in the container filesystem could be
lost when the container is recreated.

Stop it before starting the Compose-managed service, because both cannot
bind the same host ports:

``` powershell
docker stop dreamy_ellis
```

**Keep the stopped temporary container for now. Do not remove it until
the new deployment is verified and any data-preservation concerns are
resolved.**

## 5. Create `compose.yml`

Create the file in the project root:

``` powershell
New-Item -ItemType File -Force compose.yml
```

Put this complete configuration in `compose.yml`:

``` yaml
services:
  qdrant:
    image: qdrant/qdrant:v1.20.3
    container_name: hybrid-rag-qdrant
    restart: unless-stopped

    ports:
      - "6333:6333"
      - "6334:6334"

    volumes:
      - qdrant_storage:/qdrant/storage

    environment:
      QDRANT__LOG_LEVEL: INFO

volumes:
  qdrant_storage:
    name: hybrid-rag-qdrant-storage
```

### Configuration overview

  -----------------------------------------------------------------------
  Setting                             Purpose
  ----------------------------------- -----------------------------------
  `qdrant/qdrant:v1.20.3`             Pins the server version

  `container_name`                    Predictable container name

  `restart: unless-stopped`           Restarts after Docker restarts
                                      unless manually stopped

  `6333:6333`                         Maps the REST API to the Windows
                                      host

  `6334:6334`                         Maps the gRPC API to the Windows
                                      host

  `qdrant_storage:/qdrant/storage`    Persists Qdrant data in a named
                                      Docker volume

  `QDRANT__LOG_LEVEL`                 Sets logging to INFO
  -----------------------------------------------------------------------

## 6. Validate the Compose configuration

``` powershell
docker compose -f compose.yml config
```

Resolve any YAML or configuration errors before starting Qdrant.

## 7. Start Qdrant

``` powershell
docker compose -f compose.yml up -d
```

## 8. Verify container, ports, and volume

List running containers:

``` powershell
docker ps
```

Check port mappings:

``` powershell
docker port hybrid-rag-qdrant
```

List Docker volumes:

``` powershell
docker volume ls
```

The named volume should appear:

``` text
hybrid-rag-qdrant-storage
```

Verify the volume mount:

``` powershell
docker inspect --format '{{json .Mounts}}' hybrid-rag-qdrant
```

It should show the named volume mounted at `/qdrant/storage`.

Inspect recent logs:

``` powershell
docker logs --tail 30 hybrid-rag-qdrant
```

## 9. Test the Qdrant REST API

Test the root endpoint from Windows PowerShell:

``` powershell
Invoke-RestMethod http://localhost:6333
```

Test the collections endpoint:

``` powershell
Invoke-RestMethod http://localhost:6333/collections
```

A newly initialized instance should return a successful response with an
empty collections list.

Open the dashboard in a browser:

``` text
http://localhost:6333/dashboard
```

## 10. Useful lifecycle commands

Stop the service without removing its container or volume:

``` powershell
docker compose -f compose.yml stop
```

Start it again:

``` powershell
docker compose -f compose.yml start
```

Restart it:

``` powershell
docker compose -f compose.yml restart
```

Follow logs:

``` powershell
docker compose -f compose.yml logs -f qdrant
```

Stop and remove the Compose-managed container and network:

``` powershell
docker compose -f compose.yml down
```

The named volume is retained by this command. **Do not add `-v` unless
you deliberately intend to delete the Qdrant data volume.**

Recreate/start the service:

``` powershell
docker compose -f compose.yml up -d
```

## 11. Step 6A acceptance checklist

-   [ ] Qdrant Python client installed in the project environment.
-   [ ] `uv pip check` reports no broken requirements.
-   [ ] Docker Engine and Docker Compose are accessible.
-   [ ] `compose.yml` validates successfully.
-   [ ] Container `hybrid-rag-qdrant` is running.
-   [ ] Host ports 6333 and 6334 are mapped.
-   [ ] Named volume `hybrid-rag-qdrant-storage` exists.
-   [ ] The volume is mounted at `/qdrant/storage`.
-   [ ] `http://localhost:6333` responds from Windows.
-   [ ] `http://localhost:6333/collections` responds successfully.

## 12. Current status and next step

The Qdrant Python client installation and Docker tooling checks
succeeded. The temporary `dreamy_ellis` container had no host port
mappings or persistent storage; it was stopped and intentionally
retained.

Next, complete the Compose deployment and verify the REST API. After
infrastructure verification, implement and test the Python-side Qdrant
connection component.

Do not proceed to collection creation or vector insertion until the
infrastructure checks pass.
