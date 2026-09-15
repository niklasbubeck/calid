/**
 * CaLID project tables — TanStack Table v8 + React 18 (CDN).
 */
import React from "https://esm.sh/react@18.2.0";
import { createRoot } from "https://esm.sh/react-dom@18.2.0/client";
import {
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  useReactTable,
} from "https://esm.sh/@tanstack/react-table@8.20.5?deps=react@18.2.0";

import {
  table1Data,
  table2Data,
  table5Data,
} from "./paper-data.mjs";

const e = React.createElement;

function lpipsHeader() {
  return e(
    "span",
    null,
    "LPIPS",
    e("sub", null, "alex"),
    " ↓"
  );
}

function genHeader(sub, arrow) {
  return e("span", null, "Gen. Time", e("sub", null, sub), " ", arrow);
}

function numCell(ctx) {
  const v = ctx.getValue();
  return e("span", { className: "num" }, v == null ? "—" : String(v));
}

function modelCell(ctx) {
  const v = ctx.getValue();
  if (ctx.row.original.calid) return e("strong", null, v);
  return v;
}

function calidRowClass(row) {
  return row.original.calid ? "paper-row-calid" : undefined;
}

/** Merge repeated label cells (Table I Dim.; Table II Region). */
function rowSpanState(rowIndex, rows, field) {
  const val = rows[rowIndex].original[field];
  if (rowIndex > 0 && rows[rowIndex - 1].original[field] === val) {
    return { omit: true };
  }
  let span = 1;
  for (let i = rowIndex + 1; i < rows.length; i++) {
    if (rows[i].original[field] === val) span++;
    else break;
  }
  return { omit: false, span };
}

function tdProps(cell) {
  const cls = cell.column.columnDef.meta?.tdClass;
  return cls ? { className: cls } : {};
}

function DataTable({ columns, data, rowSpanColumnId, tableClassName }) {
  const table = useReactTable({
    data,
    columns,
    getCoreRowModel: getCoreRowModel(),
  });

  const rows = table.getRowModel().rows;

  const tableCls =
    "paper-table" + (tableClassName ? " " + tableClassName : "");

  return e(
    "table",
    { className: tableCls },
    e(
      "thead",
      null,
      table.getHeaderGroups().map((headerGroup) =>
        e(
          "tr",
          { key: headerGroup.id },
          headerGroup.headers.map((header) => {
            /* Placeholder = slot covered by rowspan above; a real <th> breaks column alignment. */
            if (header.isPlaceholder) return null;
            return e(
              "th",
              {
                key: header.id,
                colSpan: header.colSpan,
                rowSpan: header.rowSpan,
              },
              flexRender(header.column.columnDef.header, header.getContext())
            );
          })
        )
      )
    ),
    e(
      "tbody",
      null,
      rows.map((row) =>
        e(
          "tr",
          { key: row.id, className: calidRowClass(row) },
          row.getVisibleCells().flatMap((cell) => {
            if (rowSpanColumnId && cell.column.id === rowSpanColumnId) {
              const info = rowSpanState(row.index, rows, rowSpanColumnId);
              if (info.omit) return [];
              return [
                e(
                  "td",
                  {
                    key: cell.id,
                    rowSpan: info.span,
                    ...tdProps(cell),
                  },
                  flexRender(cell.column.columnDef.cell, cell.getContext())
                ),
              ];
            }
            return [
              e(
                "td",
                { key: cell.id, ...tdProps(cell) },
                flexRender(cell.column.columnDef.cell, cell.getContext())
              ),
            ];
          })
        )
      )
    )
  );
}

function buildTable1() {
  const h = createColumnHelper();
  return [
    h.accessor("dim", {
      header: "Dim.",
      cell: (ctx) => ctx.getValue(),
    }),
    h.accessor("model", {
      header: "Model",
      cell: modelCell,
    }),
    h.accessor("psnr", { header: "PSNR ↑", cell: numCell }),
    h.accessor("ssim", { header: "SSIM ↑", cell: numCell }),
    h.accessor("lpips", { header: lpipsHeader, cell: numCell }),
    h.accessor("rfid", { header: "rFID ↓", cell: numCell }),
    h.accessor("gen", { header: () => genHeader("128", "↓"), cell: numCell }),
  ];
}

function buildTable2() {
  const h = createColumnHelper();
  const labelMeta = { tdClass: "paper-td-label" };
  return [
    h.accessor("region", {
      header: "Region",
      cell: (ctx) => ctx.getValue(),
      meta: labelMeta,
    }),
    h.accessor("model", {
      header: "Model",
      cell: modelCell,
      meta: labelMeta,
    }),
    h.accessor("dice", { header: "Dice ↑", cell: numCell }),
    h.accessor("asd", { header: "ASD ↓", cell: numCell }),
    h.accessor("hd", { header: "HD ↓", cell: numCell }),
    h.accessor("assd", { header: "ASSD ↓", cell: numCell }),
  ];
}

function buildTable5() {
  const h = createColumnHelper();
  return [
    h.accessor("phenotype", {
      header: "Phenotype",
      cell: (ctx) => ctx.getValue(),
    }),
    h.accessor("diffae", { header: "DiffAE [18]", cell: numCell }),
    h.accessor("dmcvr", { header: "DMCVR [21]", cell: numCell }),
    h.accessor("calid2d", { header: "CaLID+ (2D)", cell: numCell }),
    h.accessor("orig2d", { header: "Original (2D)", cell: numCell }),
    h.accessor("calid2dt", { header: "CaLID+ (2D+T)", cell: numCell }),
    h.accessor("orig2dt", { header: "Original (2D+T)", cell: numCell }),
  ];
}

function mount(id, columns, data, options = {}) {
  const node = document.getElementById(id);
  if (!node) return;
  const root = createRoot(node);
  root.render(
    e(DataTable, {
      columns,
      data,
      rowSpanColumnId: options.rowSpanColumnId,
      tableClassName: options.tableClassName,
    })
  );
}

function staggerBlocks() {
  document.querySelectorAll("#tables .paper-table-block").forEach((el, i) => {
    el.style.animationDelay = Math.min(i * 0.06, 0.5) + "s";
    el.classList.add("paper-table-block--in");
  });
}

mount("mount-table-1", buildTable1(), table1Data, { rowSpanColumnId: "dim" });
mount("mount-table-2", buildTable2(), table2Data, {
  rowSpanColumnId: "region",
  tableClassName: "paper-table--seg",
});
mount("mount-table-5", buildTable5(), table5Data);

staggerBlocks();
