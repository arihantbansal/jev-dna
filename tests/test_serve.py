from jev_dna.serve import public_file


def test_only_regular_public_files_inside_dist_are_served(tmp_path):
    dist = tmp_path / "web" / "dist"
    (dist / "_astro").mkdir(parents=True)
    (dist / "index.html").touch()
    (dist / "_astro" / "app.js").touch()
    (dist / "lucide").mkdir()
    (dist / "lucide" / "index.html").touch()
    (dist / ".git").mkdir()
    (dist / ".git" / "config").touch()
    outside = tmp_path / "private.txt"
    outside.touch()
    (dist / "escape").symlink_to(outside)

    assert public_file("/", dist) == "/index.html"
    assert public_file("/lucide", dist) == "/lucide/index.html"
    assert public_file("/lucide/", dist) == "/lucide/index.html"
    assert public_file("/_astro/app.js?v=1", dist) == "/_astro/app.js"
    for path in ("/_astro", "/.git/config", "/%2egit/config", "/../../private.txt",
                 "/%2e%2e/%2e%2e/private.txt", "/escape"):
        assert public_file(path, dist) is None, path
