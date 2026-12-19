from symbiont_data.registry import REGISTRY


def main() -> None:
    for emb in REGISTRY.values():
        print(f"{emb.id} {emb.version} dof={emb.dof} quat={emb.quat_convention} fp={emb.fingerprint()[:12]}")


if __name__ == "__main__":
    main()
