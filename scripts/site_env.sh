# Export site roots from site.local.yaml. Missing file is fine.
# shellcheck disable=SC1090
_site_yaml=""
_dir="${PWD}"
while [[ "${_dir}" != "/" ]]; do
  if [[ -f "${_dir}/site.local.yaml" ]]; then
    _site_yaml="${_dir}/site.local.yaml"
    break
  fi
  _dir="$(dirname "${_dir}")"
done
if [[ -n "${_site_yaml}" ]]; then
  while IFS= read -r _line; do
    _line="${_line%%#*}"
    _line="${_line#"${_line%%[![:space:]]*}"}"
    [[ "${_line}" == *:* ]] || continue
    _k="${_line%%:*}"
    _v="${_line#*:}"
    _v="${_v#"${_v%%[![:space:]]*}"}"
    _v="${_v%"${_v##*[![:space:]]}"}"
    _v="${_v#\"}"
    _v="${_v%\"}"
    _v="${_v#\'}"
    _v="${_v%\'}"
    [[ -z "${_v}" || "${_v}" == "null" ]] && continue
    case "${_k}" in
      pixi_ssm) export PIXI_SSM="${PIXI_SSM:-${_v}}" ;;
      conda_channel) export CMC_CONDA_CHANNEL="${CMC_CONDA_CHANNEL:-${_v}}" ;;
      ops_suites_root) export CMC_OPS_SUITES_ROOT="${CMC_OPS_SUITES_ROOT:-${_v}}" ;;
      spooki_dir) export SPOOKI_DIR="${SPOOKI_DIR:-${_v}}" ;;
      classifier_root) export CMC_CLASSIFIER_ROOT="${CMC_CLASSIFIER_ROOT:-${_v}}" ;;
      ssm_python) export CMC_SSM_PYTHON="${CMC_SSM_PYTHON:-${_v}}" ;;
      librmn_prefix) export CMC_LIBRMN_PREFIX="${CMC_LIBRMN_PREFIX:-${_v}}" ;;
      publish_dir) export CMC_PUBLISH_DIR="${CMC_PUBLISH_DIR:-${_v}}" ;;
      ci_secrets_file) export CMC_CI_SECRETS_FILE="${CMC_CI_SECRETS_FILE:-${_v}}" ;;
      georef_ci_grids) export AETHER_GEOREF_GRIDS="${AETHER_GEOREF_GRIDS:-${_v}}" ;;
      matrix_source) export AETHER_MATRIX_SOURCE="${AETHER_MATRIX_SOURCE:-${_v}}" ;;
      spi_colormap_dir) export SPI_COLORMAP_DIR="${SPI_COLORMAP_DIR:-${_v}}" ;;
      wms_colormap_dir) export CMC_WMS_COLORMAP_DIR="${CMC_WMS_COLORMAP_DIR:-${_v}}" ;;
    esac
  done < "${_site_yaml}"
fi
unset _site_yaml _dir _line _k _v
