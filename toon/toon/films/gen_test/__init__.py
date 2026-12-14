_FILM_ATTRS = ("audio", "fps", "frame_spec", "out_path", "prewarm", "shots", "timeline", "total_frames", "finish",
               "caption_style")


def __getattr__(name):  # lazy: importing gen_test.sets_fit (pet_rock does) must not load film.py / whale-test timings
    if name in _FILM_ATTRS:
        from . import film
        return getattr(film, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
