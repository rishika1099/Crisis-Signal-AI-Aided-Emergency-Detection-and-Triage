"""Local US city names used for blocking, never for verifying a user's location."""

import json
from crisissignal.archives.fetch_calls import DATA


def build():
    import geonamescache

    places = {
        c["name"].lower()
        for c in geonamescache.GeonamesCache().get_cities().values()
        if c["countrycode"] == "US" and c["population"] >= 40000
    }
    places -= set(
        "normal mobile rescue commerce union reading orange spring surprise college station town center independence paradise police enterprise concord media society washington national park".split()
    )
    DATA.mkdir(exist_ok=True, parents=True)
    (DATA / "cities.json").write_text(json.dumps(sorted(places)))


if __name__ == "__main__":
    build()


def build_localities():
    """Include smaller US localities. Keep the old index for baseline comparisons."""
    import geonamescache
    from crisissignal.models.build import tokens

    places = {
        " ".join(tokens(c["name"]))
        for c in geonamescache.GeonamesCache(min_city_population=1000)
        .get_cities()
        .values()
        if c["countrycode"] == "US"
    }
    DATA.mkdir(exist_ok=True, parents=True)
    (DATA / "localities.json").write_text(json.dumps(sorted(places)))
