# Учебник Aegis

Исходники книги на AsciiDoc. Нужен только Docker.

```
docs/textbook/scripts/build.sh            # сайт
docs/textbook/scripts/build.sh --pdf      # сайт и PDF каждой части
docs/textbook/scripts/build.sh --all      # ещё и вся книга одним PDF
docker compose -f docs/textbook/compose.yaml up -d site    # http://localhost:8091
```

Результат лежит в `docs/textbook/build/site`, PDF - в `aegis/ru/_exports`. Любое предупреждение останавливает сборку.

Требования и содержание: [brief.md](brief.md). Если книга дописывается по одной главе, в `antora-playbook.yml` под `numbering.js` можно на время поставить `gaps: true`: тогда номер разрешено пропустить, но не переставить.
