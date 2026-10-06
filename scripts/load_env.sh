# Sourced by the scripts beside it, before they apply their defaults: exports
# each KEY=value line of the repo-root .env that the shell has not already set,
# as benchmarks.citynav.paths.load_env does for the Python entry points. A value is
# read as a shell word, so ~ expands and quotes are honoured.
_repo_env_file="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.env"
if [ -f "$_repo_env_file" ]; then
  while IFS= read -r _repo_env_line || [ -n "$_repo_env_line" ]; do
    _repo_env_line="${_repo_env_line#"${_repo_env_line%%[![:space:]]*}"}"
    _repo_env_line="${_repo_env_line#export }"
    [[ "$_repo_env_line" =~ ^([A-Za-z_][A-Za-z0-9_]*)= ]] || continue
    _repo_env_key="${BASH_REMATCH[1]}"
    [ -n "${!_repo_env_key+x}" ] && continue
    eval "export $_repo_env_line"
  done < "$_repo_env_file"
fi
unset _repo_env_file _repo_env_line _repo_env_key
