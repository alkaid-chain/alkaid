# Alkaid chain startup diagnosis (2027-01-01 21:09 +08 report)

## Measured (ct8, CET = +08-7h)
- 13:45 snapshot height 425000; blocks.log/votes.log last write 13:58
  all 4 validators; no validator processes at 14:09-14:10 check;
  public RPC closed connections after ~10s; gateway stats still 200.
- run.sh (cron */5) restarted all 4 at 14:11; height 425707 at
  restart, then 425753 -> 425763 in 10s (1 block/s), public RPC
  0.41-0.48s. Halt window approx 13:58-14:11 CET (~13 min).
- Host load averages 5.5-10.8 throughout; node.log shows no panic
  before death (log appends only at restart) -- death cause
  unproven (host/jail kill suspected, not code panic evidence).
- Data sizes per validator: blocks.log 493KB, snapshot.json 13KB,
  votes.log 4.0MB.

## Root causes
1. Recovery latency is cron granularity (5 min) + probe timeouts +
   host load, not node startup: local cold start RPC up 0.085s
   fresh, 1.88s replaying 2500 blocks + 1.45MB votes.
2. Fresh-node sync could NEVER catch up: no snapshot transfer in
   P2P; peers retain only last 10000 blocks (prune) / 1000 in log,
   so GETBLOCKS from height 1 returned un-acceptable recent blocks
   paged 16 at a time forever. This is the "new node won't start"
   path at height 425k.

## Local fix (not deployed)
- cin: alkaid-chain/src/node.rs GETSNAPSHOT/SNAPSHOT/
  SNAPSHOT_REQUIRED fast-sync: gap > 2000 blocks installs peer's
  signed snapshot (validator signer + state_hash + conservation
  verified by chain_from_snapshot), persists it, then pages the
  remainder. Backups *.bak-20270101-fastsync.
- Test fast_sync_snapshot_fresh_node: fresh node catches 2500-block
  peer, restart recovers from persisted snapshot. Full cargo test
  --release: 38+9+20 passed, 0 failed.
- Trust note: snapshot signed by 1 of 4 validators (existing
  snapshot format); quorum-signed checkpoint is future work.

## Production plan (needs HEXUXIU go-ahead, not executed)
1. Cross-compile FreeBSD binary, backup ct8 binary + data dirs
   (existing pattern ~/alkaid/backup-*), deploy, restart validators
   one at a time (quorum 3/4 keeps finality), verify height/RPC.
2. run.sh: cron */5 -> */1, add flock + timestamped start log so
   death time/cause is recorded; expected recovery <2 min.
3. Expected fresh-node start after deploy: snapshot 13KB +
   <=1000 retained blocks paging = seconds, vs never before.
