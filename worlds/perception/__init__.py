"""Robot-agnostic perception: observation crop + detection contract.

The SAM detect client is imported lazily by its consumers so that
``import worlds.perception`` stays lightweight: the runtime talks to a SAM 3.1
endpoint over HTTP via ``sam.detect_client``.
"""
