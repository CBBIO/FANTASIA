Reference data setup
====================

GOA November 2026
-----------------

The PostgreSQL reference backup ``fantasia-goa-2026-11-multilayer.backup``
is about 8.5 GiB. It covers the final layer, two blocks before the final
layer, and layers at 75% and 50% encoder depth for all five reference models.
Select layer ``0`` for final-layer annotation. The version-specific
`Zenodo record <https://doi.org/10.5281/zenodo.25086406>`_ includes checksums and
provenance for the backup.

.. warning::

   Use this backup with FANTASIA Full 4.2.0 (PIS 3.2.1). Regenerate query
   embeddings made with earlier versions before running lookup. Mixing embeddings from different
   preprocessing or pooling conventions can silently change the annotations.

Restore the reference
---------------------

Start PostgreSQL and RabbitMQ, then download and restore the backup:

.. code-block:: bash

   poetry run fantasia initialize \
     --config ./config/prott5_test.yaml \
     --base_directory ./lookup \
     --log_path ./lookup/logs \
     --embeddings_url 'https://zenodo.org/records/25086406/files/fantasia-goa-2026-11-multilayer.backup?download=1'

If the backup is already on disk, pass its local path or ``file://`` URL to
``--embeddings_url``. FANTASIA restores it directly from that location.

.. warning::

   The initializer resets the configured database's ``public`` schema before
   restoring the dump. Use a dedicated FANTASIA database.

The downloaded dump is retained below ``lookup/embeddings/``. Software model
and layer selections must exist in the restored reference. The repository does
not currently implement automatic checksum verification; retain Zenodo
metadata and calculate a local SHA-256 checksum when provenance is required.

Earlier references
------------------

The `previous final-layer backup <https://zenodo.org/records/17795871>`_ and
`previous multilayer backup <https://zenodo.org/records/17793273>`_ support
reproduction with the corresponding earlier code.
