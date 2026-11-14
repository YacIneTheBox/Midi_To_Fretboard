# Journal des modifications

## 2026-11-14 — Sécurité du serveur (`server.py`)
- **S1** : le nom de fichier envoyé est nettoyé (`safe_upload_name`) : basename seul, caractères filtrés, extensions audio autorisées uniquement → plus d'écriture hors du dossier temporaire.
- **S2** : suppression du CORS `*` et de `do_OPTIONS` ; les POST sont refusés (403) si l'en-tête `Origin` n'est pas `http://localhost:8000` / `http://127.0.0.1:8000`.
- **S2** : contrôle de l'en-tête `Host` sur GET/HEAD/POST (protection DNS rebinding).
- **S3** : écoute sur `127.0.0.1` au lieu de toutes les interfaces.
- **S3** : seul `guitarFretVisu/` est servi (plus le dépôt ni `.git`) ; `/guitarFretVisu/...` redirige vers `/...`. Nouvelle URL : `http://localhost:8000/index.html`.
- `solved_progression.json` reste écrit à la racine du projet (`PROJECT_DIR`).
- Effet de bord : ouvrir `index.html` en `file://` ne peut plus envoyer d'audio au serveur ; passer par `http://localhost:8000/`.

## 2026-11-14 — Documentation
- Ajout de `README.md` : installation (2 venvs + ffmpeg), commandes `main.py` / `server.py` / tests, fonctionnement du pipeline, rôle des fichiers, limites connues.

## 2026-11-14 — Erreur 403 à l'import audio
- Cause : interface ouverte en `file://` (Origin `null`), refusée par la protection S2.
- `server.py` : le 403 renvoie un message JSON clair (affiché dans l'interface) et loggue l'Origin/Host refusés.
- `server.py` : ouvre automatiquement `http://localhost:8000/index.html` au démarrage (désactivable avec `--no-browser`).
- `index.html` : si la page n'est pas servie en http, message explicite au lieu d'envoyer la requête.
- README : mention de l'ouverture automatique / `--no-browser`.
