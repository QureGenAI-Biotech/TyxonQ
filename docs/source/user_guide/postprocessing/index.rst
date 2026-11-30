==============
Postprocessing
==============

TyxonQ results are counts first. Postprocessing operates on normalized count
dictionaries rather than pretending that hardware returned a state vector.

Counts expectations
===================

.. code-block:: python

   from tyxonq.postprocessing.counts_expval import expval_pauli_terms

   values = expval_pauli_terms(counts, terms)

Build the term list once and evaluate all terms against the same counts. Avoid
rerunning a circuit for each Pauli term.

Readout mitigation
==================

Configure postprocessing on the circuit before execution:

.. code-block:: python

   results = (
       circuit.postprocessing(method="readout_mitigation")
       .device(provider="tyxonq", device="homebrew_s2", shots=4096)
       .run(wait_async_result=True)
   )
   print(results[0]["postprocessing"])

The configured output is stored beside raw counts and metadata; raw counts are
not discarded.

Hamiltonian grouping
====================

.. code-block:: python

   from tyxonq.libs.hamiltonian_encoding.hamiltonian_grouping import (
       group_qubit_operator_terms,
   )

   constant, groups = group_qubit_operator_terms(qop, num_qubits)

Grouping is a library utility. Shot count is a device runtime option.

Precision and bit order
=======================

- Check that counts sum to the requested shot count.
- Use ``result_meta`` to confirm measurement order before interpreting bitstrings.
- Do not reverse bitstrings without that metadata.
- Statistical error scales approximately as ``1 / sqrt(shots)``.

Generated references
====================

.. toctree::
   :maxdepth: 1

   ../../api/postprocessing/generated/tyxonq.postprocessing.rst
   ../../api/postprocessing/generated/tyxonq.postprocessing.counts_expval.rst
   ../../api/postprocessing/generated/tyxonq.postprocessing.error_mitigation.rst
   ../../api/postprocessing/generated/tyxonq.postprocessing.readout.rst
