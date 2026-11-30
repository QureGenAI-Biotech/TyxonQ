===========
Credentials
===========

Credentials are provider-scoped. TyxonQ resolves them in this order:

1. explicit keyword arguments on ``run()`` or ``device()``;
2. ``tq.set_token(..., provider=...)`` for the current process;
3. the TyxonQ-namespaced environment variable for that provider;
4. a provider SDK environment variable, where the SDK defines one.

Never write a real token, JWT, private key or password into source code or Git.
Use a terminal prompt or a secret manager, and export the value only into the
process that runs the job.

.. code-block:: python

   import getpass
   import tyxonq as tq

   token = getpass.getpass("Provider token: ")
   tq.set_token(token, provider="tyxonq", device="homebrew_s2")

Environment variables by provider
==================================

.. list-table::
   :header-rows: 1
   :widths: 18 44 38

   * - Provider
     - TyxonQ variable
     - Provider-specific variables
   * - ``tyxonq``
     - ``TYXONQ_API_KEY``
     - ``TYXONQ_BASE_URL``, ``TYXONQ_API_VERSION``
   * - ``qcos``
     - —
     - ``QCOS_ACCESS_KEY``, ``QCOS_SECRET_KEY``; or ``WUYUE_ENDPOINT`` with
       ``WUYUE_USER_ID``, ``WUYUE_CUSTOMER_ID`` and optional ``WUYUE_SOURCE``
   * - ``lqcloud``
     - ``TYXONQ_LQCLOUD_API_KEY``
     - ``LQCLOUD_API_KEY``
   * - ``guodun``
     - ``TYXONQ_GUODUN_TOKEN``
     - —
   * - ``spinq``
     - —
     - ``TYXONQ_SPINQ_USERNAME``, ``TYXONQ_SPINQ_KEYFILE``, optional
       ``TYXONQ_SPINQ_HOST``; alternatively ``.pypirc [spinqcloud]``
   * - ``spinqlab``
     - —
     - ``TYXONQ_SPINQLAB_HOST``, ``TYXONQ_SPINQLAB_PORT``,
       ``TYXONQ_SPINQLAB_ACCOUNT``, ``TYXONQ_SPINQLAB_PASSWORD``
   * - ``quafu``
     - ``TYXONQ_QUAFU_TOKEN``
     - ``QPU_API_TOKEN``
   * - ``ibm``
     - —
     - No production credential path; interoperability skeleton only

Scope and fallback rules
========================

* ``tq.set_token`` is process-local. It does not persist credentials to disk.
* Non-TyxonQ providers do not fall back to ``TYXONQ_API_KEY``. This prevents a
  cloud key from being sent to an unrelated vendor SDK.
* ``spinq`` uses an SSH key pair: register the public key in the SpinQ account
  page and pass the matching **private** key file to the SDK. Do not pass the
  ``.pub`` file.
* ``qcos`` NO_AUTH mode is selected by WuYueSDK when ``WUYUE_ENDPOINT`` is set.
  In that mode the SDK prefers the environment endpoint over an explicit
  ``endpoint=`` argument.
* Device names may include a provider prefix such as ``qcos::``; the driver
  removes it before calling the upstream SDK.

Listing devices
===============

.. code-block:: python

   import tyxonq as tq

   print(tq.api.list_devices(provider="qcos"))

A provider with no configured credentials may still list simulator entries but
return an empty hardware section. This is normal and avoids leaking device
information before authentication.
