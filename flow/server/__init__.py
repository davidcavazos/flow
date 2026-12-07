"""The server: an OpenAI-compatible endpoint over flow's engine.

``app`` is the HTTP surface and where the side effects live; the logic is the pure modules it calls
-- ``chat`` (request -> prompt/kwargs), ``parse`` (markup -> structure), ``tools`` (tool-call
conventions), ``thinking`` (the thinking split), ``wire`` (OpenAI schemas) -- over ``manager``
(what is loaded, LRU eviction) and ``mlx`` (the one place mlx-vlm's server surface is touched).
"""