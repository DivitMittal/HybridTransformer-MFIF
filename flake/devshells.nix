{
  inputs,
  lib,
  ...
}: {
  imports = [inputs.devshell.flakeModule];

  perSystem = {
    pkgs,
    config,
    ...
  }: {
    devshells.default = {
      devshell = rec {
        name = "HybridTransformer-MFIF";
        motd = "{202}Welcome to {91}${name} {202}devshell!{reset} \n $(menu)";
        startup = {
          git-hooks.text = ''
            ${config.pre-commit.installationScript}
          '';
        };
        packages = lib.attrsets.attrValues {
          inherit
            (pkgs)
            ### LSPs & Formatters
            ## Nix
            nixd
            alejandra
            ## Python
            black
            ;
          python-lsp-server = pkgs.python312Packages.python-lsp-server;
          py2nb = pkgs.writeShellScriptBin "py2nb" ''
            exec ${pkgs.uv}/bin/uv tool run py2nb "$@"
          '';
        };
      };
    };
  };
}
