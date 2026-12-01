"""Deployment-contract guards for the four things that blocked a real deploy.

Each test here pins an invariant that was *false* until the commit adding this
file, and each was chosen because its regression is silent -- the stack keeps
working on the machine that broke it, and only fails somewhere else, later:

* **The frontend image must build from a clean checkout.** It used to
  ``COPY localhost+2-key.pem``, which ``.gitignore`` excludes as ``*.pem``. On a
  developer's machine the file was there from ``scripts/setup-tls.sh``, so the
  build worked; on a fresh clone it could not build at all. CI hid this by
  minting a throwaway self-signed pair purely to satisfy the COPY.

* **The backend must publish no host port.** A published 8000 is a second
  entrance that bypasses nginx, and with it every ``limit_req`` zone and the
  ``X-Forwarded-For`` handling that makes per-IP limiting address a client
  rather than nginx.

* **Both images must carry a registry tag.** Without ``image:``, compose names
  a build ``<project>-backend``, which exists only in the daemon that built it:
  nothing to push, no digest to roll back to, and deploying means rebuilding
  from source on the target host.

* **The external network and volume must have a provisioner.** ``external:
  true`` means compose refuses to start until they exist and will not create
  them, so the only way to stand this stack up was to build a second repo first.

The path resolution below is the repo's existing cross-context idiom
(``SharedDeltaThresholdTests``): ``../..`` from ``Backend/tests`` is the repo
root on the host and, via the bind mounts declared in ``docker-compose.yml``,
the same absolute paths inside the ``backend-test`` container. So unlike the
older ``/compose``-only contract tests, these run in both places -- including on
the host in CI, which is where a clean checkout actually gets exercised.
"""
from __future__ import annotations

import os
import re
import unittest

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))


def _repo_file(*parts: str) -> str:
    """Absolute path to a repo file, host or container.

    On the host this walks up out of ``Backend/tests``. In the container
    ``/app/tests/../..`` is ``/``, and the compose mounts land these files at
    ``/Frontend/...`` -- the same absolute paths this produces. One expression,
    both contexts.
    """
    return os.path.normpath(os.path.join(_HERE, "..", "..", *parts))


def _compose_path() -> str:
    """The compose file, preferring the repo-relative copy.

    The container mount target is ``/compose/docker-compose.yml`` rather than
    ``/docker-compose.yml`` (it predates this file), so both are tried. Neither
    existing is a hard failure, not a skip: these tests are the only thing
    standing between the repo and a silent return to un-deployable images, and
    a guard that skips when it cannot find its subject is a guard that reports
    green the day someone deletes the mount.
    """
    for candidate in (_repo_file("docker-compose.yml"), "/compose/docker-compose.yml"):
        if os.path.isfile(candidate):
            return candidate
    raise AssertionError(
        "docker-compose.yml not found at either the repo-relative path or "
        "/compose/docker-compose.yml -- the deployment contract cannot be "
        "checked, which is the same as not checking it."
    )


def _load(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _read(path: str) -> str:
    assert os.path.isfile(path), (
        f"{path} not found -- the deployment contract cannot be checked. "
        "Inside the test container this means the bind mount declared in "
        "docker-compose.yml's backend-test service is missing."
    )
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def _copy_sources(dockerfile: str) -> list[str]:
    """Build-context sources of every ``COPY`` in ``dockerfile``.

    ``COPY --from=<stage>`` is excluded on purpose: its source is an earlier
    build stage, not the checkout, so it can never be the reason a clean clone
    fails to build. Line continuations are joined first so a wrapped COPY is
    not read as an unrelated line.
    """
    joined = re.sub(r"\\\n\s*", " ", dockerfile)
    sources: list[str] = []
    for line in joined.splitlines():
        stripped = line.strip()
        if not stripped.upper().startswith("COPY "):
            continue
        parts = stripped.split()[1:]
        if any(part.startswith("--from=") for part in parts):
            continue
        parts = [p for p in parts if not p.startswith("--")]
        sources.extend(parts[:-1])  # last token is the destination
    return sources


def _executable_lines(script: str) -> str:
    """``script`` with shell comments removed.

    Contract tests that grep a script must not be satisfiable by prose. Measured
    blind on 2026-08-28: ``provision.sh`` names ``earthdata_data`` in its header
    comment as well as in the command that creates it, so deleting the actual
    creation left the plain substring check green. Stripping comments first is
    what makes the assertion about behaviour rather than about documentation.
    """
    out = []
    for line in script.splitlines():
        stripped = re.sub(r"(^|\s)#.*$", "", line).rstrip()
        if stripped:
            out.append(stripped)
    return "\n".join(out)


def _mount_source(mount: object) -> str:
    """The host side of a volume entry, in either compose syntax."""
    if isinstance(mount, dict):
        return str(mount.get("source", ""))
    return str(mount).split(":")[0]


def _mount_read_only(mount: object) -> bool:
    if isinstance(mount, dict):
        return bool(mount.get("read_only"))
    return str(mount).endswith(":ro")


def _port_strings(service: dict) -> list[str]:
    """Every published port on ``service``, in both compose syntaxes."""
    entries = service.get("ports") or []
    out: list[str] = []
    for entry in entries:
        if isinstance(entry, dict):  # long syntax
            host_ip = entry.get("host_ip", "")
            published = entry.get("published", "")
            target = entry.get("target", "")
            out.append(f"{host_ip}:{published}:{target}".lstrip(":"))
        else:
            out.append(str(entry))
    return out


# TLS material, by any of the names it has worn or might. Matched against COPY
# sources; `certs` catches a directory copy, which the extensions would not.
_TLS_PATTERN = re.compile(r"(\.pem|\.key|\.crt|certs?/|mkcert|localhost\+)", re.I)


class FrontendImageBuildsFromACleanCheckoutTests(unittest.TestCase):
    """The frontend image must not depend on files a clone does not have."""

    def test_no_tls_material_is_copied_into_the_image(self):
        sources = _copy_sources(_read(_repo_file("Frontend", "Dockerfile")))
        offenders = [s for s in sources if _TLS_PATTERN.search(s)]
        self.assertEqual(
            offenders, [],
            f"Frontend/Dockerfile COPYs TLS material from the build context: "
            f"{offenders}. Those files are gitignored, so the image cannot be "
            "built from a clean checkout -- the build only succeeds on a machine "
            "that already ran scripts/setup-tls.sh. Mount the keypair at "
            "/etc/nginx/certs instead (docker-compose.yml already does).",
        )

    def test_a_private_key_never_enters_the_build_context(self):
        """Belt and braces: even a COPY of `.` must not sweep the key in.

        ``COPY . .`` in the builder stage copies the whole Frontend directory,
        and ``scripts/setup-tls.sh`` writes the keypair inside it. Without a
        .dockerignore entry the key would ride into a layer of the *builder*
        stage -- invisible in the final image, still present in the build cache
        and in anything exported from that stage.
        """
        ignored = _read(_repo_file("Frontend", ".dockerignore"))
        entries = {
            line.strip() for line in ignored.splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        for required in ("certs/", "*.pem"):
            self.assertIn(
                required, entries,
                f"Frontend/.dockerignore does not exclude {required!r}, so "
                "`COPY . .` can pull the TLS private key into a build layer.",
            )


class TlsIsSuppliedByTheDeploymentTests(unittest.TestCase):
    """nginx's cert paths and the compose mount must agree.

    These live in two files that no build step checks against each other. A
    change to either alone yields a container that fails to start with an
    unhelpful OpenSSL error about a path nobody mounted.
    """

    #: Where nginx.conf points, and where docker-compose.yml must mount.
    CERT_DIR = "/etc/nginx/certs"

    def test_nginx_reads_the_certificate_from_the_mounted_directory(self):
        conf = _read(_repo_file("Frontend", "nginx.conf"))
        directives = dict(
            re.findall(r"^\s*(ssl_certificate|ssl_certificate_key)\s+(\S+);", conf, re.M)
        )
        self.assertEqual(
            set(directives), {"ssl_certificate", "ssl_certificate_key"},
            "nginx.conf no longer declares both TLS directives",
        )
        for name, path in directives.items():
            self.assertTrue(
                path.startswith(self.CERT_DIR + "/"),
                f"nginx.conf's {name} points at {path!r}, outside the mounted "
                f"{self.CERT_DIR}. Nothing supplies a file there, so nginx will "
                "fail to start.",
            )

    def test_compose_mounts_a_keypair_where_nginx_expects_one(self):
        frontend = _load(_compose_path())["services"]["frontend"]
        targets = [
            str(entry).split(":")[1]
            for entry in (frontend.get("volumes") or [])
            if isinstance(entry, str) and len(str(entry).split(":")) >= 2
        ]
        self.assertIn(
            self.CERT_DIR, targets,
            f"the frontend service does not mount anything at {self.CERT_DIR} "
            f"(mount targets: {targets}). The image deliberately carries no "
            "private key, so without this mount the container cannot serve TLS.",
        )

    def test_the_entrypoint_guard_is_shipped_and_executable(self):
        """The guard turns a missing mount into a sentence instead of an
        OpenSSL error. nginx's entrypoint *silently ignores* a script that is
        not executable, so the Dockerfile must chmod it -- a checkout does not
        reliably preserve the bit on every platform.
        """
        dockerfile = _read(_repo_file("Frontend", "Dockerfile"))
        guard = "docker-entrypoint.d/10-require-tls-cert.sh"
        self.assertTrue(
            os.path.isfile(_repo_file("Frontend", guard)),
            f"Frontend/{guard} is missing",
        )
        self.assertIn(guard, dockerfile, f"Frontend/Dockerfile does not ship {guard}")
        self.assertRegex(
            dockerfile, r"chmod \+x /docker-entrypoint\.d/10-require-tls-cert\.sh",
            "the guard is copied but never made executable, so nginx's "
            "entrypoint will skip it and the missing-mount case goes back to "
            "surfacing as an OpenSSL error.",
        )

    def test_the_entrypoint_guard_has_unix_line_endings(self):
        """A CRLF shebang makes the kernel look for an interpreter named
        ``/bin/sh\\r``, and report the *script* as missing:

            /docker-entrypoint.d/10-require-tls-cert.sh: not found   (exit 127)

        Measured 2026-08-28 by building the image from a CRLF copy. The message
        names a file that is plainly present, so it sends you hunting for a
        broken COPY. It appears only after a commit and a fresh Windows clone
        (``core.autocrlf=true`` is the Git-for-Windows default) -- the exact
        path this whole change exists to make work -- which is why it is pinned
        here rather than left to be discovered.
        """
        raw = open(
            _repo_file("Frontend", "docker-entrypoint.d", "10-require-tls-cert.sh"), "rb"
        ).read()
        self.assertNotIn(
            b"\r\n", raw,
            "the nginx entrypoint guard has CRLF line endings; the container "
            "will fail to start with a misleading 'not found'.",
        )

    def test_gitattributes_keeps_container_scripts_unix_on_a_windows_clone(self):
        """The working copy being LF today is not the invariant -- what a fresh
        clone produces is. Without a ``.gitattributes`` rule, checkout converts
        it and the test above passes on the machine that broke it.
        """
        attributes = _read(_repo_file(".gitattributes"))
        rules = [
            line.split() for line in attributes.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        sh_rule = [r for r in rules if r and r[0] == "*.sh"]
        self.assertTrue(
            sh_rule, ".gitattributes has no rule for *.sh, so a Windows clone "
            "checks shell scripts out with CRLF and any that a container "
            "executes will fail with 'not found'.",
        )
        self.assertIn(
            "eol=lf", sh_rule[0],
            f"the *.sh rule {sh_rule[0]} does not pin eol=lf",
        )


class BackendReceivesTheSignalThatStartsItsShutdownTests(unittest.TestCase):
    """The shutdown drain is only reachable if SIGTERM reaches uvicorn.

    Everything the shutdown path does -- telling each reader its turn was
    interrupted, handing the threads back, flushing what the turns had
    buffered -- hangs off uvicorn running its lifespan shutdown. Docker sends
    SIGTERM to PID 1 and to nothing else, and a shell form that does not
    ``exec`` leaves ``sh`` as PID 1 with uvicorn as its child. ``sh`` does not
    forward the signal: it dies, the kernel takes the container down with it,
    and uvicorn is killed without ever shutting down.

    Observed live: with a turn running, the process was gone in 2.5s with no
    shutdown log, no ``interrupted`` entry, and a raw network error for the
    reader. A larger ``stop_grace_period`` doesn't help -- nothing waits on it.
    """

    def test_the_server_stops_waiting_for_connections_that_never_close(self):
        """A turn always has an SSE reader attached, so this is every deploy.

        uvicorn's graceful shutdown waits for in-flight requests *before* it
        runs the lifespan shutdown. The GET that carries a turn is in-flight
        for the whole turn and only ends when the turn's terminal entry is
        written -- which the drain writes, in the lifespan shutdown. Without a
        bound on the wait those two wait for each other: measured live, the
        log stopped at "Waiting for connections to close." and no drain, no
        `interrupted` entry and no claim release ever happened.
        """
        with open(_repo_file("Backend", "Dockerfile"), "r", encoding="utf-8") as handle:
            dockerfile = handle.read()
        started = [
            line for line in dockerfile.splitlines()
            if line.strip().startswith(("CMD", "ENTRYPOINT")) and "uvicorn" in line
        ]
        self.assertTrue(started, "the backend image declares no server command")
        self.assertIn(
            "--timeout-graceful-shutdown", started[0],
            "uvicorn will wait indefinitely for the SSE stream carrying a "
            "chat turn, and that stream is waiting for the drain that runs "
            "after the wait. Bound it.",
        )

    def test_the_stop_budget_covers_the_shutdown_it_has_to_wait_for(self):
        """Docker's default is 10s, and the shutdown is a sum, not a step.

        Connections wait, then the MCP client stops, the Supabase warm task
        stops, the registry drains (bounded separately), the log flushes and
        the pool closes. A budget under that sum turns a graceful shutdown
        into a SIGKILL at the last moment, which is the case this whole path
        exists to avoid -- and does it silently, because the work simply
        stops partway.
        """
        backend = _load(_compose_path())["services"]["backend"]
        grace = backend.get("stop_grace_period")
        self.assertIsNotNone(
            grace,
            "the backend declares no stop_grace_period, so Docker's default "
            "10s is the whole budget for the shutdown sequence above.",
        )
        seconds = int(re.sub(r"[^0-9]", "", str(grace)) or 0)
        self.assertGreaterEqual(
            seconds, 20,
            f"stop_grace_period is {grace}. The connection wait and the drain "
            "alone are bounded at 5s each, before the MCP stop, the warm stop "
            "and the pool close.",
        )

    def test_the_backend_image_execs_its_server_so_it_is_pid_one(self):
        with open(_repo_file("Backend", "Dockerfile"), "r", encoding="utf-8") as handle:
            dockerfile = handle.read()
        entry = [
            line.strip() for line in dockerfile.splitlines()
            if line.strip().startswith(("CMD", "ENTRYPOINT"))
        ]
        self.assertTrue(entry, "the backend image declares no CMD or ENTRYPOINT")
        server = [line for line in entry if "uvicorn" in line]
        self.assertEqual(
            len(server), 1,
            f"expected exactly one line starting the server, found {server}",
        )
        started = server[0]
        # Only the shell form has this problem: an exec-form CMD is already
        # PID 1. The shell form is here because $PORT has to be expanded.
        if '"sh"' in started or "'sh'" in started or started.startswith(("CMD sh", "ENTRYPOINT sh")):
            self.assertIn(
                "exec uvicorn", started,
                "the server runs under a shell that is not replaced, so `sh` "
                "is PID 1 and uvicorn is its child. Docker's SIGTERM goes to "
                "`sh`, which does not forward it, so uvicorn never runs its "
                "lifespan shutdown and the turn drain never executes: every "
                "deploy interrupts every in-flight turn without telling "
                "anyone. Prefix the command with `exec`.",
            )


class BackendIsReachableOnlyThroughTheEdgeTests(unittest.TestCase):
    def test_the_backend_publishes_no_host_port(self):
        backend = _load(_compose_path())["services"]["backend"]
        published = _port_strings(backend)
        self.assertEqual(
            published, [],
            f"the backend service publishes {published}. A host mapping is a "
            "second entrance that bypasses nginx: requests arriving on it skip "
            "every limit_req zone and carry whatever X-Forwarded-For they "
            "please. Use docker-compose.debug.yml when you need it locally.",
        )

    def test_the_debug_overlay_binds_to_loopback_only(self):
        """The overlay exists so the base file can stay closed. It is only a
        safe escape hatch while it stays bound to 127.0.0.1 -- published on
        0.0.0.0 it reopens the hole to the whole network.

        Every service, not just the backend: the overlay grew a second entry
        for the event log's Redis, which takes no credentials at all and would
        hand any host on the network every chat turn's narration.
        """
        overlay = _load(_repo_file("docker-compose.debug.yml"))
        anything_published = False
        for name, service in overlay["services"].items():
            for entry in _port_strings(service):
                anything_published = True
                with self.subTest(service=name, mapping=entry):
                    self.assertTrue(
                        entry.startswith("127.0.0.1:"),
                        f"docker-compose.debug.yml publishes {entry!r} for "
                        f"{name!r}, which is not bound to loopback -- on a "
                        "shared or internet-facing host that exposes it to "
                        "the whole network.",
                    )
        self.assertTrue(anything_published, "the debug overlay no longer publishes anything")

    def test_the_edge_does_not_serve_metrics(self):
        """/api/ forwards every path to the backend, so without its own
        location /api/metrics would publish model ids, token counts and memory
        figures to anyone. Prometheus scrapes the backend directly instead.
        """
        conf = _executable_lines(_read(_repo_file("Frontend", "nginx.conf")))
        for path in ("/api/metrics", "/api/metrics/"):
            with self.subTest(path=path):
                self.assertRegex(
                    conf,
                    rf"location\s*=\s*{re.escape(path)}\s*\{{\s*return\s+404\s*;\s*\}}",
                    f"nginx.conf no longer returns 404 for {path}, so the /api/ "
                    "proxy serves the backend's metrics to the internet.",
                )


class ObservabilityStaysOnTheHostTests(unittest.TestCase):
    """Prometheus, Alertmanager and Grafana hold every metric the backend
    exports, so they are reachable from the host only and start only when
    asked for."""

    SERVICES = (
        "prometheus", "alertmanager", "grafana", "cadvisor", "postgres-exporter", "redis-exporter",
        "loki", "alloy", "socket-proxy", "grafana-db-reader",
    )
    # Runs psql against db, so it follows db's image rather than a pin of its own.
    FOLLOWS_DB_IMAGE = "grafana-db-reader"

    def setUp(self):
        self.services = _load(_compose_path())["services"]

    def test_the_stack_starts_only_with_its_profile(self):
        for name in self.SERVICES:
            with self.subTest(service=name):
                self.assertEqual(self.services[name].get("profiles"), ["observability"])

    def test_cadvisor_runs_unprivileged_with_read_only_host_mounts(self):
        cadvisor = self.services["cadvisor"]
        self.assertFalse(cadvisor.get("privileged", False))
        self.assertNotIn("devices", cadvisor)
        for mount in cadvisor["volumes"]:
            with self.subTest(mount=mount):
                self.assertTrue(_mount_read_only(mount), "cAdvisor only reads the host")

    def test_cadvisor_mounts_only_the_two_sockets_it_needs(self):
        """Either socket is root on the host whatever the mount says, so no
        directory that holds other sockets is mounted, only these two."""
        sources = {_mount_source(mount) for mount in self.services["cadvisor"]["volumes"]}
        self.assertNotIn("/var/run", sources)
        self.assertNotIn("/run", sources)
        sockets = {source for source in sources if source.endswith(".sock")}
        self.assertEqual(sockets, {"/var/run/docker.sock", "/run/containerd/containerd.sock"})

    def test_a_missing_socket_stops_compose(self):
        """With the short syntax Docker creates an empty directory where a
        socket is missing, and the service runs on without it."""
        for name in ("cadvisor", "socket-proxy"):
            for mount in self.services[name]["volumes"]:
                if not _mount_source(mount).endswith(".sock"):
                    continue
                with self.subTest(service=name, socket=_mount_source(mount)):
                    self.assertIsInstance(mount, dict, "use the long syntax, so create_host_path can be set")
                    self.assertIs(mount.get("bind", {}).get("create_host_path"), False)

    def test_only_grafana_publishes_a_port(self):
        for name in self.SERVICES:
            if name == "grafana":
                continue
            with self.subTest(service=name):
                self.assertEqual(
                    _port_strings(self.services[name]), [],
                    f"{name} publishes a port; Prometheus and Grafana reach it over "
                    "the compose network, and docker-compose.debug.yml maps "
                    "Prometheus to loopback when you need its UI.",
                )

    def test_grafana_is_bound_to_loopback(self):
        published = _port_strings(self.services["grafana"])
        self.assertTrue(published, "Grafana publishes no port at all")
        for entry in published:
            with self.subTest(mapping=entry):
                self.assertTrue(entry.startswith("127.0.0.1:"), f"Grafana publishes {entry!r} beyond loopback")

    def test_images_are_pinned(self):
        self.assertEqual(self.services[self.FOLLOWS_DB_IMAGE]["image"], self.services["db"]["image"])
        for name in self.SERVICES:
            if name == self.FOLLOWS_DB_IMAGE:
                continue
            image = str(self.services[name]["image"])
            with self.subTest(service=name, image=image):
                tag = image.rpartition(":")[2]
                self.assertRegex(tag, r"\d+\.\d+\.\d+", "pin an exact version, so CI checks what runs")

    def test_grafana_has_no_default_password(self):
        grafana = self.services["grafana"]
        self.assertEqual(grafana["environment"]["GF_SECURITY_ADMIN_PASSWORD"], "${GRAFANA_ADMIN_PASSWORD:-}")
        script = "\n".join(str(part) for part in grafana["entrypoint"])
        self.assertIn('[ -z "$$GF_SECURITY_ADMIN_PASSWORD" ]', script)
        self.assertIn("exit 1", script)

    def test_the_slack_webhook_is_read_from_a_file(self):
        config = _read(_repo_file("observability", "alertmanager", "alertmanager.yml"))
        self.assertNotRegex(config, r"(?m)^\s*(slack_)?api_url\s*:", "a webhook URL is a secret; keep it in .env")
        self.assertIn("api_url_file: /alertmanager/slack_webhook_url", config)

    def test_only_the_proxy_and_cadvisor_mount_a_socket(self):
        for name in self.SERVICES:
            sources = [_mount_source(m) for m in self.services[name].get("volumes") or []]
            sockets = [s for s in sources if s.endswith(".sock") or s in ("/var/run", "/run")]
            with self.subTest(service=name):
                if name == "socket-proxy":
                    self.assertEqual(sockets, ["/var/run/docker.sock"])
                    self.assertTrue(all(_mount_read_only(m) for m in self.services[name]["volumes"]))
                elif name != "cadvisor":
                    self.assertEqual(sockets, [], f"{name} mounts a host socket; Alloy reaches Docker through socket-proxy")

    def test_the_socket_proxy_passes_only_reads(self):
        """POST=0 refuses every method but GET. Of the GET groups, Alloy needs
        container lists, details and logs, and network lists; exec, archive,
        export and image access stay off."""
        environment = {k: str(v) for k, v in self.services["socket-proxy"]["environment"].items()}
        self.assertEqual(environment.get("POST"), "0")
        enabled = {k for k, v in environment.items() if v == "1"}
        self.assertEqual(enabled, {"CONTAINERS", "ALLOW_LOGS", "NETWORKS", "EVENTS", "PING", "VERSION"})
        self.assertTrue(self.services["socket-proxy"].get("read_only"))
        self.assertIn("tcp://socket-proxy:2375", _read(_repo_file("observability", "alloy", "config.alloy")))

    def test_grafana_starts_without_the_backend_or_database(self):
        """The dashboards are needed most when the backend is down, so Grafana
        waits only for its own data stores, and the role setup only for the
        database."""
        self.assertLessEqual(set(self.services["grafana"]["depends_on"]), {"prometheus", "loki"})
        self.assertEqual(set(self.services["grafana-db-reader"]["depends_on"]), {"db"})
        for name in ("grafana", "grafana-db-reader"):
            script = "\n".join(str(part) for part in self.services[name]["entrypoint"])
            with self.subTest(service=name):
                self.assertIn('[ -z "$$GRAFANA_DB_PASSWORD" ]', script)
                self.assertIn("exit 1", script)

    def test_ci_checks_the_rules_and_configs(self):
        workflow = re.sub(
            r"\\\n\s*", " ", _executable_lines(_read(_repo_file(".github", "workflows", "backend-ci.yml")))
        )
        for tool, command in (("promtool", "check config"), ("promtool", "test rules"), ("amtool", "check-config")):
            with self.subTest(command=f"{tool} {command}"):
                self.assertRegex(workflow, rf"--entrypoint {tool} \S+ {command} ")
        self.assertRegex(workflow, r'"\$loki" -config\.file=/etc/loki/loki\.yml -verify-config')
        self.assertRegex(workflow, r'"\$alloy" validate /etc/alloy/config\.alloy')


class ImagesAreReleasableArtifactsTests(unittest.TestCase):
    """Both built services must carry a registry-qualified, taggable name."""

    def test_built_services_declare_a_registry_image(self):
        compose = _load(_compose_path())
        for name in ("backend", "frontend"):
            with self.subTest(service=name):
                image = compose["services"][name].get("image")
                self.assertIsNotNone(
                    image,
                    f"the {name} service has no `image:`, so its build is named "
                    f"<project>-{name} and exists only in the daemon that built "
                    "it. There is nothing to push and no digest to roll back to.",
                )
                self.assertIn(
                    "/", image,
                    f"the {name} image {image!r} has no registry/namespace, so "
                    "it cannot be pushed anywhere.",
                )
                self.assertIn(
                    ":", image.rsplit("/", 1)[-1],
                    f"the {name} image {image!r} carries no tag.",
                )

    def test_the_image_tag_is_overridable_without_editing_the_compose_file(self):
        """A hardcoded tag means releasing edits a tracked file, and a deploy
        host cannot pin a version at all. Both halves must be variables.

        Asserted per service against the parsed ``image`` value, not as a
        substring of the whole file. The file-wide version of this check was
        measured blind on 2026-08-28: hardcoding the *backend* image left the
        frontend's ``${IMAGE_REGISTRY}`` in the text, and the test passed while
        half the stack had become unreleasable. YAML does not expand ``${...}``,
        so the literal is exactly what compose will later interpolate.
        """
        compose = _load(_compose_path())
        for name in ("backend", "frontend"):
            image = compose["services"][name].get("image") or ""
            for var in ("IMAGE_REGISTRY", "IMAGE_TAG"):
                with self.subTest(service=name, var=var):
                    self.assertIn(
                        "${" + var, image,
                        f"the {name} image {image!r} hardcodes {var}, so its "
                        "coordinates cannot be set per-environment: releasing "
                        "means editing a tracked file, and a deploy host cannot "
                        "pin a version.",
                    )

    def test_a_workflow_actually_pushes_the_images(self):
        """Tagging without pushing is a rename. The tags are only worth
        anything if something publishes them.
        """
        parsed = yaml.safe_load(
            _read(_repo_file(".github", "workflows", "release.yml"))
        )
        steps = [
            step
            for job in parsed["jobs"].values()
            for step in job.get("steps", [])
        ]
        pushing = [
            step for step in steps
            if str(step.get("uses", "")).startswith("docker/build-push-action")
            and step.get("with", {}).get("push") in (True, "true")
        ]
        self.assertTrue(
            pushing,
            "release.yml never runs docker/build-push-action with push: true, "
            "so no image ever reaches a registry.",
        )


class SharedResourcesAreProvisionedTests(unittest.TestCase):
    """The `external` network and volume must have something that creates them.

    ``external: true`` means compose refuses to start the stack until they
    exist and will not create them itself. For a long time the only thing that
    did was another repo's first ``docker compose up``, which made a second
    stack a hard prerequisite for starting this one -- including for the
    ground/EPA-only path, which never contacts the MCP.
    """

    def test_every_external_resource_is_created_by_the_provisioning_script(self):
        compose = _load(_compose_path())
        # Comments stripped: the script *documents* both resource names in its
        # header, so a plain substring search stays green even after the code
        # that creates one is deleted.
        script = _executable_lines(_read(_repo_file("scripts", "provision.sh")))

        external = [
            name for name, spec in (compose.get("networks") or {}).items()
            if isinstance(spec, dict) and spec.get("external")
        ] + [
            name for name, spec in (compose.get("volumes") or {}).items()
            if isinstance(spec, dict) and spec.get("external")
        ]
        self.assertTrue(
            external, "no external resources found -- has the compose file changed shape?"
        )

        for name in external:
            with self.subTest(resource=name):
                self.assertIn(
                    name, script,
                    f"{name!r} is declared `external: true` but "
                    "scripts/provision.sh never mentions it, so a fresh host "
                    "has no supported way to create it and `docker compose up` "
                    "fails before starting anything.",
                )

    def test_the_provisioned_network_carries_the_compose_ownership_label(self):
        """Measured, not stylistic. This stack joins ``earthdata_net`` as
        external and does not care about labels, but harmony-retrieval-mcp
        declares the same network non-external. When compose finds a network it
        means to create already present, it compares
        ``com.docker.compose.network`` against its own key and hard-fails on a
        mismatch::

            network earthdata_net was found but has incorrect label
            com.docker.compose.network set to "" (expected: "earthdata_net")

        So a plain ``docker network create`` here bricks ``docker compose up``
        in that repo. Verified on Compose v2.40.3: unlabeled exits 1, correctly
        labelled exits 0, and a *wrong* label exits 1 -- the label is the whole
        difference. (Volumes only warn, which is why just the network is
        careful.)
        """
        script = _executable_lines(_read(_repo_file("scripts", "provision.sh")))
        self.assertRegex(
            script, r"--label\s+[\"']?com\.docker\.compose\.network=",
            "provision.sh creates the shared network without a "
            "com.docker.compose.network label, which makes the stack that owns "
            "that network refuse to start.",
        )


def _compose_default(expr: str) -> str:
    """The literal compose will use when the variable is unset.

    ``${VAR:-default}`` and ``${VAR-default}`` both fall back; a bare
    ``${VAR}`` has no default and yields the empty string, which is what
    compose itself would substitute. Returned as text, because the two values
    this file compares are written in different units and are normalised by
    :func:`_mem_to_mb` rather than by string equality.
    """
    match = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::?-(.*))?\}", expr.strip())
    if match is None:
        return expr.strip()
    return match.group(2) or ""


def _mem_to_mb(value: str) -> int:
    """A compose memory string in MB.

    Compose accepts ``b``/``k``/``m``/``g`` suffixes and a bare byte count, so
    ``8g``, ``8192m`` and ``8589934592`` are the same ceiling written three
    ways. Comparing the strings would make this test pass or fail on spelling;
    comparing the magnitudes makes it about the contract.
    """
    text = value.strip().lower()
    match = re.fullmatch(r"(\d+)\s*([bkmg]?)", text)
    assert match is not None, f"{value!r} is not a compose memory value"
    amount, unit = int(match.group(1)), match.group(2)
    factor = {"": 1, "b": 1, "k": 1024, "m": 1024 ** 2, "g": 1024 ** 3}[unit]
    return amount * factor // (1024 ** 2)


class TheMemoryCeilingIsDeclaredAndEnforcedTests(unittest.TestCase):
    """The container's memory ceiling must exist, and the backend must know it.

    Measured on the live stack 2026-09-01: ``/sys/fs/cgroup/memory.max`` read
    ``max``. With no limit the container grows until the *host* OOM killer picks
    a victim -- and it may well pick Postgres, so a runaway chart render can take
    the database with it. ``mem_limit`` confines the blast radius to the
    container that caused it, which ``restart: unless-stopped`` then recovers.

    But a ceiling alone makes things *worse*, not better: it lowers the point at
    which kills happen without doing anything to keep the process underneath it.
    So these tests also pin the second half -- the backend is told what its
    ceiling is, and derives its admission limit from that number. The two live in
    different files (compose declares ``mem_limit``, Python enforces N), and
    nothing but this test stops them drifting apart. Drift is silent in the worst
    direction: a lowered ``mem_limit`` with an unchanged N is an OOM that the
    admission control was supposed to have prevented.
    """

    def _backend(self) -> dict:
        return _load(_compose_path())["services"]["backend"]

    def test_the_backend_declares_a_memory_limit(self):
        self.assertIn(
            "mem_limit", self._backend(),
            "the backend service declares no mem_limit, so the container may "
            "grow until the host OOM killer intervenes and chooses which "
            "container dies -- possibly the database rather than the backend "
            "that caused it.",
        )

    def test_the_memory_limit_is_overridable_per_environment(self):
        """A dev box and the deployment host do not have the same headroom, and
        one tracked file serves both. Hardcoding the ceiling means the smaller
        machine either edits a tracked file or runs with a limit it cannot
        honour -- measured 2026-09-01: this dev host caps its WSL VM at 4 GiB,
        where the deployment target is 8 GiB."""
        mem_limit = str(self._backend().get("mem_limit", ""))
        self.assertIn(
            "${BACKEND_MEM_LIMIT", mem_limit,
            f"mem_limit is {mem_limit!r}, which hardcodes the ceiling. The same "
            "compose file has to serve a 4 GiB dev VM and an 8 GiB deployment.",
        )

    def test_the_backend_is_told_the_ceiling_it_must_stay_under(self):
        env = self._backend().get("environment") or {}
        self.assertIn(
            "BACKEND_MEM_LIMIT_MB", env,
            "the backend is not told its own memory ceiling. A process cannot "
            "read its cgroup limit portably (it is 'max' when unset, and differs "
            "across cgroup v1/v2), so the ceiling has to be passed in -- "
            "otherwise the admission limit is a guess unrelated to the container "
            "it is protecting.",
        )

    def test_the_advertised_ceiling_matches_the_enforced_one(self):
        """The number compose enforces and the number Python plans against must
        be the same number.

        These are two separate keys that a reader would assume move together.
        They do not: raising ``mem_limit`` alone buys no throughput because N
        never rises, and lowering it alone reintroduces the OOM at a lower
        ceiling with admission control still sized for the old one. Asserted on
        the *defaults*, since that is what an environment which sets neither
        variable will actually run with.
        """
        backend = self._backend()
        environment = backend.get("environment") or {}
        # Stated rather than assumed: without this the test dies on a raw
        # KeyError, which reads as a broken test rather than as the missing
        # declaration the sibling tests above name precisely.
        for key, holder in (("mem_limit", backend), ("BACKEND_MEM_LIMIT_MB", environment)):
            self.assertIn(
                key, holder,
                f"{key} is absent, so the two halves of the memory contract "
                "cannot be compared -- see the sibling tests in this class.",
            )
        declared = _mem_to_mb(_compose_default(str(backend["mem_limit"])))
        advertised = int(_compose_default(str(environment["BACKEND_MEM_LIMIT_MB"])))
        self.assertEqual(
            declared, advertised,
            f"compose limits the container to {declared} MB but tells the "
            f"backend it has {advertised} MB. The admission limit is derived "
            "from the second number and enforced against the first, so any gap "
            "is either wasted capacity or an OOM that admission control was "
            "supposed to prevent.",
        )


class TheContractsRemainCheckableTests(unittest.TestCase):
    """The bind mounts these tests read through must not silently vanish.

    Without this, deleting a mount turns the checks above into no-ops inside
    the test container rather than into failures -- the exact failure mode this
    repo has already measured once with ``jobCard.js``.
    """

    #: Every file the tests above read that lives outside ``./Backend``, this
    #: image's build context. Each must be bind-mounted for the container run --
    #: `docker compose --profile test run backend-test` is the documented local
    #: gate, so a contract that only holds on the host is one the gate misses.
    REQUIRED_MOUNTS = (
        "./Backend/Dockerfile:/Backend/Dockerfile:ro",
        "./Frontend/Dockerfile:/Frontend/Dockerfile:ro",
        "./Frontend/nginx.conf:/Frontend/nginx.conf:ro",
        "./Frontend/.dockerignore:/Frontend/.dockerignore:ro",
        "./Frontend/docker-entrypoint.d:/Frontend/docker-entrypoint.d:ro",
        "./docker-compose.debug.yml:/docker-compose.debug.yml:ro",
        "./observability:/observability:ro",
        "./scripts/provision.sh:/scripts/provision.sh:ro",
        "./.github/workflows/release.yml:/.github/workflows/release.yml:ro",
        "./.github/workflows/backend-ci.yml:/.github/workflows/backend-ci.yml:ro",
        "./.gitattributes:/.gitattributes:ro",
    )

    def test_backend_test_mounts_every_file_the_contracts_read(self):
        backend_test = _load(_compose_path())["services"]["backend-test"]
        mounts = [str(entry) for entry in (backend_test.get("volumes") or [])]
        for required in self.REQUIRED_MOUNTS:
            with self.subTest(mount=required):
                self.assertIn(
                    required, mounts,
                    f"backend-test does not mount {required!r}; the deployment "
                    "contract that reads it cannot be checked inside the "
                    "container, where the documented local gate runs.",
                )


if __name__ == "__main__":
    unittest.main()


class TurnEventLogIsDeployedAndTestedTests(unittest.TestCase):
    """The chat turn event log needs a Redis, and so do its tests.

    Those tests skip when none is reachable, which keeps a host-side
    ``pytest`` runnable and is also how the module could silently stop being
    covered. Asserting the deployment, the test profile and CI each carry the
    dependency makes that skip mean "on a developer's host" and nothing else.
    """

    def test_the_backend_is_told_where_the_event_log_lives(self):
        backend = _load(_compose_path())["services"]["backend"]
        self.assertIn(
            "REDIS_URL", backend.get("environment") or {},
            "the backend has no REDIS_URL, so it cannot reach the turn event "
            "log and refuses to boot.",
        )

    def test_the_test_profile_runs_against_a_real_redis(self):
        backend_test = _load(_compose_path())["services"]["backend-test"]
        self.assertIn(
            "REDIS_URL", backend_test.get("environment") or {},
            "backend-test has no REDIS_URL, so test_turn_event_log.py skips "
            "every test in the container run and the module is covered by "
            "nothing anywhere.",
        )
        self.assertIn(
            "redis", backend_test.get("depends_on") or {},
            "backend-test does not depend on redis, so the suite races a "
            "service that may not be up and skips instead of failing.",
        )
        self.assertEqual(
            str((backend_test.get("environment") or {}).get("TTA_REQUIRE_REDIS")), "1",
            "backend-test does not set TTA_REQUIRE_REDIS=1, so an unreachable "
            "Redis skips the turn tests instead of failing the container run.",
        )

    def test_ci_runs_the_suite_against_a_real_redis(self):
        """CI had no Redis for as long as these tests existed: ~85 skipped on
        every run and the job stayed green."""
        workflow = _load(_repo_file(".github", "workflows", "backend-ci.yml"))
        job = workflow["jobs"]["backend"]
        self.assertIn(
            "redis", job.get("services") or {},
            "the backend CI job declares no redis service, so every "
            "Redis-backed test skips in CI.",
        )
        pytest_steps = [
            step for step in job.get("steps", [])
            if "pytest" in str(step.get("run", ""))
        ]
        self.assertTrue(pytest_steps, "the backend CI job has no step that runs pytest.")
        for step in pytest_steps:
            with self.subTest(step=step.get("name")):
                self.assertEqual(
                    str((step.get("env") or {}).get("TTA_REQUIRE_REDIS")), "1",
                    "the CI pytest step does not set TTA_REQUIRE_REDIS=1, so "
                    "losing the redis service would skip the turn tests "
                    "rather than fail the job.",
                )

    def test_the_suite_does_not_share_a_keyspace_with_live_data(self):
        """A test suite pointed at the live stack's database is how this
        project lost ~196 rows from a live jobs table once already."""
        compose = _load(_compose_path())["services"]
        live = compose["backend"]["environment"]["REDIS_URL"]
        under_test = compose["backend-test"]["environment"]["REDIS_URL"]
        self.assertNotEqual(
            live, under_test,
            f"backend-test writes to {under_test}, the same Redis database the "
            "running backend uses for live turns.",
        )

    def test_the_benchmark_does_not_share_a_keyspace_with_live_data(self):
        """The benchmark reads .env, so its Redis must be overridden explicitly
        or it inherits whatever database the live backend uses."""
        compose = _load(_compose_path())["services"]
        live = compose["backend"]["environment"]["REDIS_URL"]
        benchmark = compose["benchmark"]["environment"]["REDIS_URL"]
        self.assertNotEqual(
            live, benchmark,
            f"the benchmark writes to {benchmark}, the same Redis database the "
            "running backend uses for live turns.",
        )

    def test_redis_publishes_no_host_port(self):
        redis = _load(_compose_path())["services"]["redis"]
        published = _port_strings(redis)
        self.assertEqual(
            published, [],
            f"redis publishes {published}. Nothing outside this stack has any "
            "business reading a turn's event log; use docker-compose.debug.yml "
            "when a host-side test run needs it.",
        )

    def test_redis_declares_a_memory_limit(self):
        """The backend's ceiling is enforced and accounted for. An unbounded
        Redis beside it puts the host back in the position of choosing which
        container to kill -- which is the state mem_limit was added to end."""
        redis = _load(_compose_path())["services"]["redis"]
        self.assertIn(
            "mem_limit", redis,
            "the redis service declares no mem_limit, so its dataset bound is "
            "the only thing standing between it and the host's memory.",
        )
