# Vista SSH Key And Reusable MFA Session

TACC requires MFA for access to Vista. A public key can replace the account
password as the first factor, but it does not remove the MFA token prompt for a
new SSH session. SSH connection multiplexing lets subsequent `ssh`, `scp`, and
`rsync` commands reuse one MFA-authenticated connection.

If the goal is fully unattended automation, stop here: an SSH key does not
achieve that on Vista because a new login still requires MFA. The remaining
setup is useful only for avoiding the password and reusing one interactively
authenticated connection during a working session.

Never run `ssh-keygen` on Vista. TACC manages the remote `.ssh` directory for
internal job-script access. Generate the client key on the Mac only.

## 1. Generate A Dedicated Key On The Mac

```bash
ssh-keygen -t ed25519 -a 100 \
  -f "$HOME/.ssh/id_ed25519_tacc_vista" \
  -C "ravitejg@vista"

ssh-add --apple-use-keychain "$HOME/.ssh/id_ed25519_tacc_vista"
```

Use a passphrase. macOS Keychain can retain it without leaving an unencrypted
private key on disk.

## 2. Install The Public Key

Run this on the Mac. It will require the normal TACC password and MFA for this
setup connection:

```bash
ssh-copy-id \
  -i "$HOME/.ssh/id_ed25519_tacc_vista.pub" \
  ravitejg@vista.tacc.utexas.edu
```

This appends the public key; it must not replace Vista's existing `.ssh`
directory or keys. If Vista reports `Improper ssh configuration!`, stop and use
the TACC Login Support Tool instead of rewriting the remote directory.

## 3. Add A Local SSH Alias

Add this block to the Mac's `~/.ssh/config`:

```sshconfig
Host vista
  HostName vista.tacc.utexas.edu
  User ravitejg
  IdentityFile ~/.ssh/id_ed25519_tacc_vista
  IdentitiesOnly yes
  AddKeysToAgent yes
  UseKeychain yes
  ControlMaster auto
  ControlPath ~/.ssh/tacc-%C
  ControlPersist 8h
  ServerAliveInterval 60
  ServerAliveCountMax 3
```

Validate the local configuration:

```bash
ssh -G vista >/dev/null
```

## 4. Authenticate Once And Reuse The Session

```bash
ssh -MNf vista
ssh -O check vista
```

The first command should use the key instead of requesting the TACC password,
but it will still request MFA. The second should report a running master. While
that master remains alive, these commands reuse it without another login:

```bash
ssh vista hostname
rsync -avh --progress ./local-directory/ vista:/absolute/remote/directory/
rsync -avh --progress vista:/absolute/remote/directory/ ./local-directory/
```

Close the reusable session when finished:

```bash
ssh -O exit vista
```

After the master expires or the network connection breaks, the next connection
requires a fresh MFA token. Fully unattended password-and-MFA-free SSH access is
not supported by TACC policy.
