#!/bin/sh
# Starts CouchDB on loopback, waits for it, then execs the gym
# server ("$@", default `server`). The gym creates its own
# per-session databases, so no data is loaded here.
set -eu
: "${COUCHDB_USERNAME:=admin}" "${COUCHDB_PASSWORD:=password}"
export COUCHDB_USERNAME COUCHDB_PASSWORD
cat > /opt/couchdb/etc/local.d/aog.ini <<EOF
[couchdb]
single_node = true
[cluster]
n = 1
[chttpd]
bind_address = 127.0.0.1
[log]
level = warning
[admins]
${COUCHDB_USERNAME} = ${COUCHDB_PASSWORD}
EOF
/opt/couchdb/bin/couchdb &
i=0
until curl -fs -u "${COUCHDB_USERNAME}:${COUCHDB_PASSWORD}" \
    http://127.0.0.1:5984/_up >/dev/null; do
  i=$((i + 1))
  [ "$i" -le 240 ] || { echo "CouchDB not up after 60 s" >&2; exit 1; }
  sleep 0.25
done
exec "$@"
