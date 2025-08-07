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
          py2nb = pkgs.writeScriptBin "py2nb" ''
            exec ${pkgs.uv}/bin/uv tool run --from py2nb py2nb "$@"
          '';
          nb2py = pkgs.writeScriptBin "nb2py" ''
            exec ${pkgs.uv}/bin/uv tool run --from py2nb nb2py "$@"
          '';
        };
      };
    };
  };
}
