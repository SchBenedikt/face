# User guide – Face Search step by step

Face Search finds faces **in your own, locally indexed photo collection
again** – for example: “On which of my photos does this person appear?”
Everything stays on your computer; the app does not search the public web
and it is not proof of identity (hits can be false or missing – always
review them yourself).

> **Legal note:** Process only images you are authorized to use. Face data
> (embeddings) counts as biometric data – treat it like sensitive personal
> data. See also [SECURITY.md](../SECURITY.md).

## 1. Start

- Docker: `docker compose up --build`, then open http://127.0.0.1:8501.
  (Or pull `ghcr.io/schbenedikt/face:latest` and run it directly.)
- Setup script: `./scripts/start.sh` (Linux/macOS) or `scripts\start.bat` / `.\scripts\start.ps1`
  (Windows). On the very first run the script sets everything up
  automatically.
- By default the app is reachable **only on this computer** (localhost).
  Stop it with `Ctrl+C` in the terminal/window.

No photos handy? Seed synthetic demo data and explore:
`python scripts/demo_data.py` (`make demo`), then start the app.

## 2. Add images (once per folder)

The typical flow in the app is:
**Import images → name the grouped faces → Face search → People.**

1. **Import images**: upload local images (or choose a folder) – only
   images you may process. The app detects faces and reports at the end how
   many images and faces were processed.
2. **Batch processing**: for folders that already exist (e.g. `data/images`)
   use *Process New Images Only* for new images or *Update All Images*
   after a model change (see “Changing the model” below).
3. Alternatively **Web import**: only for websites you are explicitly
   authorized to import from. The app asks for authorization, does not check
   `robots.txt`, caps requests per host, and stores a provenance record
   (source, time, your confirmation) on each image. Page requests stay on the
   hostname you enter and linked same-site pages.

On the first face detection the app downloads model weights once (internet
required); afterwards everything runs locally.

## 3. Search for a person

1. In **Face search**, upload an image containing a face and select the face.
2. Fine-tune with threshold and filters (similarity, face size, name) and
   the presets *Balanced / High Precision / High Recall* (default
   threshold 0.40).
3. Results are **ranked** by similarity – the score is a ranking signal, not
   the probability that it is the same person. The hit list can be exported
   as CSV (without embeddings). Zero hits often only means: the person is
   not (yet) in the indexed collection, or the face is too small/blurry.

## 4. Assign names and review groups

1. You can give a recognized person a **name** in the results or library
   view (this initially affects only the selected face).
2. The app additionally suggests similar, still unnamed faces as **groups**
   (**Review groups**). A group collects faces from several images that
   likely show the same person; faces without a match are listed separately
   as **Single faces**. Only adopt suggestions after visually reviewing
   them – wrong assignments can be undone within the session and are logged
   with a history (who/when/from-to).
3. Under **People** you manage names; duplicate names with identical
   further details are prevented, namesakes with different details stay
   separate.
4. **Teach the grouping**: in **Review groups**, mark groups as
   **Same person** or **Not the same people** (or a single face as
   **Not this person**). The app learns locally from this feedback: faces
   you confirmed as the same person stay together, faces you marked as
   different people never share a group or a person suggestion again. The
   latest decision for a pair wins. **Reset learned feedback** removes the
   learned rules (`data/identity_feedback.json`). The same rules can be taught
   by other applications through the HTTP service (`GET/POST/DELETE
   /faces/feedback`, see [SERVICE.md](SERVICE.md)).

## 5. Library, duplicates, backups

- **Face library**: search by file name, face ID or name; filter, sort,
  delete single faces; CSV or ZIP export (images/embeddings are opt-in;
  ZIPs are capped at 128 MiB). Restoring works only with included
  embeddings and a matching model pipeline, and refuses face IDs that
  already exist. Both uploaded and recovery ZIPs enforce the compressed
  128 MiB limit before parsing; oversized input leaves the index unchanged.
- **Duplicates**: finds byte-identical image files. Before every deletion a
  preview list is checked and a recovery archive (faces + source images,
  biometric data!) is stored under `data/duplicate_backups` – keep it there
  or deliberately delete it. Restore via **Recovery archives → Restore**.
- Command line (optional): `python scripts/clean_duplicates.py --dir data/images --report`
  lists duplicates; only `--clean` (confirmation `DELETE` or `--yes`)
  deletes after cleanup.

## 6. Changing the model (Buffalo_L ↔ ArcFace)

Switching changes the embedding space: old vectors become incompatible and
are excluded from search until you re-index.

1. **Settings** automatically creates a backup of the index first; download
   it and keep it outside the app data folder (it contains sensitive
   embeddings, no original images).
2. Change the model in Settings and save.
3. Run **Batch processing → Update All Images** for *every* folder used
   (images and subfolders, scraped images). During the update, search only
   counts already reprocessed images.
4. Moving/renaming image files: reprocess the new location, then run
   *Prune missing image records*. Names are only carried over when the old
   and new face boxes match unambiguously (box matching score ≥ 0.50 from
   IoU, center distance and area ratio).

## 7. Delete data (privacy)

In **Settings → Privacy and local data** you can permanently delete:

- the indexed face index, cached thumbnails, duplicate metadata, web
  provenance records, derived embedding files and local recovery archives;
- optionally also the referenced source images and images in the folders
  managed by the app. Images in **foreign** folders are removed via the
  index references only with this option enabled.

Save a separate backup outside the app first if needed – deletion is
final. Manually exported copies are outside the app's control and must be
deleted there separately. There is no automatic retention/expiry policy.

## 8. Live camera

**Live camera** points your webcam at a face and shows the stored name
automatically when the face clearly matches a named person in your library.

1. Open **Live camera** and click **Start camera**. Allow camera access in your
   browser. Camera access works on localhost or HTTPS. The page warms up the
   face models and vector search in the background, so the very first match
   can take a moment on slower hardware.
2. Hold a face in good light in the picture. A green box with a name means the
   face matches a stored person clearly; the label updates live in the picture
   while the video runs (typically several frames per second on CPU). Orange
   boxes mark unclear matches, amber boxes show detected faces without a
   stored name.
3. Unmatched faces, weak matches and ambiguous close matches show no name.
   Use **Review groups** or **Face library** to name unknown faces first. The
   threshold slider and the active recognition profile's ambiguity margin
   control how strict a name match must be; similarity is a ranking signal,
   not proof of identity.
4. Frames stay in memory while the page is open. They are streamed to the local
   app on this device, are not added to the face index and are not saved to
   disk. If the index needs a pipeline update, name matching pauses until you
   update the index (**Batch processing -> Update All Images**). Click **Stop
   camera** to end the camera and the stream.

## Frequently asked questions

**The app warns “the searched index uses a different pipeline”.**
The model/pipeline was changed: perform step 6 above (**Batch processing →
Update All Images** for all folders). **Live camera** name matching stays
paused until this update is done.

**Why does the search find nothing?**
Check: Are images imported/indexed at all? Lower the threshold (e.g. preset
*High Recall*)? Is the query face large/sharp enough? Search only covers
your indexed collection.

**Can I share the app with others over the network?**
Only with login protection (OIDC + `FACE_ALLOWED_EMAILS`) and encrypted
access – instructions in [CONFIGURATION.md](CONFIGURATION.md) and
[SECURITY.md](../SECURITY.md). The local default mode has no login and is
meant for this computer only.

**Where is my data?**
By default `data/` in the project folder (Docker: the `face-data` volume);
layout in [ARCHITECTURE.md](ARCHITECTURE.md#data-layout).
