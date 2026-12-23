.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Sample configuration reference
==============================

Overview
--------

Checked-in YAML and JSON configuration for samples and model services,
including example values and field comments. Use the catalog to locate
settings before editing them; the operational guides explain when and how to
apply changes.

Configuration catalog
---------------------

This reference is generated directly from configuration files under each
top-level sample's ``yaml/`` and ``model-servers/yaml/`` directories in
``agent-samples/``, and from configuration files beside a direct capability
subproject. Adding a file in these locations enrolls it automatically. The
catalog also includes ``services/<service>/<package>/default.yaml`` files
that declare ``model_cache``. The sample sends each built-in model service its
section from ``model-servers/yaml/<gpu-profile>.yaml``. The service applies those overrides
to its own packaged defaults before validation.
Sample values depend on the workload and hardware. Keep field guidance beside the value as a source comment;
the generated page preserves those comments verbatim.

Refer to the generated
:doc:`Python API reference <python/xr_ai_models/index>` for public typed model
configuration fields. Operational choices, credentials, and deployment
workflows remain in the handwritten guides.

To change a sample parameter:

1. Start in ``agent-samples/<sample>/``
   and find the owning file in that sample's README or published guide.
2. Edit the checked-in YAML or JSON value, preserving its documented type.
   Resolve relative paths from the file that declares them unless the sample
   guide documents different precedence.
3. Restart the sample process that owns the file. Sample configuration is not
   hot-reloaded.
4. If the edit changes a model server, stop and restart the shared
   model stack. Refer to :doc:`/guides/customizing-model-servers` for that
   workflow.

.. xr-ai-config-reference::
