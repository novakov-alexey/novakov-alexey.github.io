+++
title="Iceberg and Paimon as building blocks of Streaming Lakehouse"
date=2026-12-13


[extra]
category="blog"
toc = true

[taxonomies]
tags = ["big data", "flink", "paimon", "iceberg"]
categories = ["architecture"]
+++

This post will uncover relatively new Data Platform architecture called Streaming Lakehouse or Streamhouse for short.
We will look back at the history of Data Lakes, why they were born and evolved into Lakehouses. Main part will be focusing on technologies for Streamhouse architecture such as Apache Flink and Paimon. Let's get started!

# Data Warehouse, Data Lake, Lakehouse, Streamhouse, any other house?

{{ <resize_image path="streaming-lakehouse/images/arch-lakehouse.png" width={620} height={680} op="fit" /> }}
<p align="center">Fig.1 Lakehouse Architecture</p>

## Data Warehouse

Before the Big Data space was created, many companies kept their historical data in data warehouses. Data warehouse was usually a licensed database software like Oracle, SQL Server, Teradata and others. Although, these databases were mainly focusing to store transactional data, they could already support relatively big volumes to store and process. Soon, the internet companies like Yahoo realised that data warehouse efficiency was not enough to aggregate more data which they started to accumulate in early 2000s. People saw that they need to store terabytes of data daily and be able to process it on cheap commodity hardware.

<!-- more -->

## Data Lake

Eventually, Hadoop project was born. Hadoop came on scene with a couple of components such as MapReduce, HDFS, Hadoop-common and YARN. Most of the time when people say Hadoop they refer to all its components. Today, in 2026 we still see that the Hadoop project makes new releases, so that data teams can upgrade their already legacy environments. There is already an old trend to replace Hadoop installation with something like Lakehouse, which we describe later. Most existing data management frameworks, especially from Apache Foundation still support HDFS as one of the file systems for data processing. Another example is `hadoop-common` library, which is "leaked" to AWS S3 integration and that led to long-lasting dependency of Hadoop in already modern frameworks. It is really hard to get rid of Hadoop project dependencies in your data platform, if you start to build one. However, many OSS projects in data management space already started to create a new wave of libraries to detach themselves from Hadoop. For example, Paimon and Iceberg try to use S3 file system via their own s3/aws libraries.

A Data Lake architecture is an idea to process all kinds of data within one platform powered by Hadoop. Engineers could store structured, semi-structured and unstructured data in distributed file system. They were writing MapReduce jobs in Java language to read data in whatever format/structure it was stored on HDFS and to process it in parallel using Hadoop distributed workers. Computation results can be stored back to HDFS or elsewhere for sharing/reporting. Such approach inspired some people to call this architecture a Data Lake. Lake comes from idea that engineers could store data in any shape and define schema when reading it, i.e. they could work with data without those typical constraints that traditional databases and data warehouse implied. 

## Lakehouse and Table Formats

Although Data Lakes were a conscious step towards "Not Only SQL" paradigm, people quickly realised that they are missing those useful tools from the RDBMS world like SQL, tables, database schemas, indexes, table statistics, changes as commits to the metadata layer, ACID transactions, time traveling and data rollbacks. Then several table formats came on the scene, all apparently around the same time. They are:

- Apache Hudi
- Delta Lake
- Apache Iceberg

- and much later we got Apache Paimon. 

All of the table formats support Parquet and ORC, some also support Avro as file formats where actual data will be eventually stored. Although, Apache Hive was already pretending to make a Data Lake as a Data Warehouse for Big Data, it did not have those important features to transition to what we call today as Lakehouse. Transactional and metadata layers in the form of a table format were the missing piece in the Data Lake to move forward.

The first three were mainly driven by big data processing frameworks like Apache Spark. However, Paimon was first introduced under a name __Flink Table Store__ and it was a part of the Apache Flink project. Now Paimon is an independent project which supports Flink, Spark and a few other data processing engines. However, its main reference engine stays Apache Flink.

Why Table Formats were so important to invent for the Lakehouse transition?

The answer is to cover the missing functionality which is available `out-of-the-box` in most RDBMSs like PostgreSQL. A table format consists of an SDK, which processing engines and programming languages use to work with table metadata and data itself. Also, it creates table metadata, usually these are separate folders stored close to the main data files like Parquet. 

A Table Format SDK together with the storage client library acts like a `thick` client which "knows" about its table data a lot more than just table schema. User's code or code within the processing engine like Spark can just use table format SDK to concurrently write and read data from the file system, build efficient execution plan based on the available metadata of the table in runtime. All this works without a server part. Every table client follows the rules in the code of SDKs which they import in their runtimes. 

The most prominent and anticipated features of table formats are:

- ACID transactions: a write either fails or succeeds, no more partial success or failure when writing or reading data. 
- Concurrency: the optimistic concurrency algorithm allows multiple clients to work at the same time to read and write data to the same table
- Update and Delete rows: this was a pain in the plain Hive table to just purge something or update. The only viable way was to use table partitions and overwrite them completely with new data to update or remove a few rows
- Merge-on-Read or Copy-on-Write modes: allows to select what needs to work faster read or write side when working with particular table
- Indexing, clustering, various filters to efficiently query data from the underlying Parquet or ORC data files. This feature allows to return result for some analytical queries just by working with the metadata layer, completely skipping the data files reading step. Although, we also have quite a lot of helpful metadata in the Parquet and ORC footers as well. Table format metadata speeds up reading and writing data to the file system by an order of magnitude. 
- Table versioning, rollbacks or time traveling. This all encompasses the same base feature of making changes to the table by using metadata layer first. When we write or delete data from the table, physical data files remain there until special snapshot expiration process takes place. This allows us to rollback table state to specific historical data time or commit it, usually called snapshot id.

# What a Lakehouse Table Consists Of

Before comparing Iceberg and Paimon it is worth to split one idea into three parts, because a "table" here is not a single object. It is:

- a **catalog** (metastore) entry, which tells every engine where the current version of the table is;
- the **metadata files** of the table: snapshots, schemas, partition specs and the lists of data files belonging to each snapshot;
- the **data files** themselves, written in a columnar format.

The catalog is what AWS Glue, Hive metastore, Gravitino, Polaris or Nessie provide. The other two layers always live in the file system next to each other, which is exactly why any engine that speaks to the storage and knows the format specification can read the table without a server in between.

{{ <resize_image path="streaming-lakehouse/images/iceberg-table-layout.png" width={620} height={680} op="fit" /> }}
<p align="center">Fig.2 Iceberg Table Layout</p>

## Columnar File Formats

Parquet and ORC are binary, compressed, column oriented formats, supported by practically every language, processing engine and BI tool. They are made for the OLAP kind of access, when a query touches several columns of a big number of rows:

```sql
SELECT client_id, sum(amount) FROM transactions
GROUP BY client_id
```

Instead of parsing records one by one, the engine reads only the column chunks it needs, uses the statistics written in the file footer to skip whole row groups and parallelises the work per column. Avro is the third name usually mentioned in this list, but it is row oriented, so table formats tend to use it for their own metadata files, not for the data. Iceberg manifests are Avro, for example.

Reading a Parquet file does not even need a cluster, `parquet4s` maps Scala case classes to the file schema directly:

```scala
libraryDependencies ++= Seq(
  "com.github.mjakubowski84" %% "parquet4s-core" % "2.23.0",
  "org.apache.hadoop" % "hadoop-client" % "<hadoop version>"
)

import com.github.mjakubowski84.parquet4s.{ParquetReader, ParquetWriter, Path}

case class User(userId: String, name: String, created: java.sql.Timestamp)

val users = Seq(User("1", "parquet", new java.sql.Timestamp(1L)))
val path = Path("path/to/local/file.parquet")

// write
ParquetWriter.of[User].writeAndClose(path, users)

// read
val parquetIterable = ParquetReader.as[User].read(path)
try
  parquetIterable.foreach(println)
finally parquetIterable.close()
```

## The Table Formats on the Market

All four names you will meet give the same baseline on top of Parquet or ORC files: Spark and Flink integrations, ACID transactions, time travel with tags, schema evolution and row level updates and deletes. What differs is history and focus.

| Format | Comes from | Worth knowing |
| --- | --- | --- |
| Apache Iceberg | Netflix, later an Apache project | the neutral specification, the most integrations (Trino, ClickHouse, Spark, Flink), the default option for data platforms |
| Apache Hudi | Uber, one of the pioneers | brought upserts into the data lake first, keeps its own CLI |
| Delta Lake | Databricks, the creators of Spark | tightest with Spark and the Databricks platform, although it works outside of it |
| Apache Paimon | the Flink community, was Flink Table Store | follows the Iceberg ideas, optimised for Flink and for streaming upserts |

# How Iceberg and Paimon Store a Table

## Iceberg Physical Layout

An Iceberg table is an ordinary directory with two subtrees inside:

```text
s3://lakehouse/iceberg_catalog/
└── table_1/
    ├── metadata/             # metadata layer
    │   ├── v5.metadata.json
    │   ├── snap-…-1.manifest-list.avro
    │   └── …-manifest.avro
    └── data/                 # data layer
        ├── <partition … 0>/*.parquet
        └── <partition … N>/*.parquet
```

The catalog keeps only a pointer to the current metadata file. That file lists the snapshots, the schema and the partition spec; every snapshot points to a manifest list, the manifest list points to manifest files, and those name the actual data and delete files with their partition values and column statistics.

A commit never rewrites anything in place: a new metadata file and the new manifests are written, and the pointer is switched atomically by the catalog. This is where all the nice features come from, because an older snapshot is still a consistent view of the table while its files are still there.

Two consequences which matter in practice:

- readers scale with the number of manifests, not with the number of rows, and pruning happens on metadata, so planning a query over thousands of partitions stays cheap;
- writers only add files, so concurrent writes need the optimistic conflict resolution of the catalog, and the physical cleanup is a separate maintenance job, never part of the commit.

## Paimon Physical Layout

Paimon keeps the same idea of a snapshot based metadata layer, but the data subtree is organised for updates rather than for append-only analytics:

{{ <resize_image path="streaming-lakehouse/images/paimon-table-layout.png" width={1100} height={430} op="fit" /> }}
<p align="center">Fig.3 Paimon Table Layout</p>

```text
s3://lakehouse/paimon_catalog/table_2/
├── snapshot/                 # latest and the list of snapshots
├── schema/                   # table schemas by version
├── manifest/                 # manifest list and manifest files
└── partition=…/
    └── bucket-0/
        ├── data-*.parquet    # LSM sorted runs by level
        └── changelog-*.parquet
```

A primary key table is a set of buckets, and each bucket is an LSM tree: fresh writes go into the small sorted runs of the lowest level and compaction moves and merges them into the bigger runs of the upper levels. Keys are hashed into buckets, so a record with the same key always lands in the same writer, which is what makes upserts cheap and keeps ordering inside a bucket. The `changelog-*` files are the record of what a compaction produced, and they are the reason a downstream job can read a table as a stream.

The difference in one sentence: Iceberg is built around immutable analytics tables which happen to accept row level changes, while Paimon is built around a mutable keyed table which happens to be analyzable.

| Question | Iceberg | Paimon |
| --- | --- | --- |
| Table without a key | append-only, the normal case | append-only, still bucketed or unaware |
| Table with a primary key | delete files plus merge on read | native LSM upsert |
| Stream of changes to the next job | not a first class citizen | `changelog-*` files and consumer ids |
| Who pays for compaction | maintenance procedures or a post-commit step | the writer job itself or an async dedicated job |
| Typical role | the bronze, silver and gold of a batch platform | the working, frequently updated state of a pipeline |

# Streamhouse: the Same Tables as a Stream

Lakehouse answers "what happened up to now", Streamhouse answers the same question with a delay measured in minutes instead of hours. The shape of the pipeline stays the same on every layer:

- a source of events, which is usually a message queue or a CDC stream from the operational databases;
- a bronze layer of raw events, appended as they arrive;
- a silver layer where the events are enriched and corrected;
- a gold layer of aggregated metrics which BI and applications read directly.

Nothing waits for a nightly batch any more: the job runs 24/7, commits small snapshots often, and the analyst sees data as fresh as the last checkpoint interval. The tables are still plain files in the object storage, so the same table can be scanned by Spark or Trino while Flink keeps writing into it.

Flink is the engine this architecture leans on, because it keeps per key state and watermarks across the whole day, and because its SQL is built for streams. Both formats are supported as Flink sinks and sources, but not symmetrically:

| Capability | Iceberg | Paimon |
| --- | --- | --- |
| Streaming read from a snapshot id or from the latest | yes, append-only tables | yes, append-only and primary key tables |
| Reading a change stream out of an upsert table | no | yes, through the changelog |
| Streaming write of an append-only table | yes | yes |
| Streaming write with upserts | limited, equality deletes | yes, the normal case |
| Lookup join against a table | via a temporal join | yes, with dynamic partition lookup |

## Table Types in One Pipeline

The usual flow inside a streaming job looks like this: load the raw events into an append-only table, transform and aggregate them, then write the result into either an append-only or an upsert table for the serving layer.

The catch is in the middle. A streaming read of an upsert table gives you the latest value per key, not the sequence of changes which produced it, so a plain `append → upsert → …` chain stops propagating updates after the second table. There are two ways around it:

- keep the change stream outside of the lakehouse, in a `upsert-kafka` style topic, and let both the table writer and the next job read from it;
- ask Paimon to materialise the change stream into the table itself.

The second one is the interesting option, and it is a table property:

```sql
ALTER TABLE orders SET (
  'changelog-producer' = 'lookup'
);
```

`input` trusts the incoming stream to already contain the changes, which is what a CDC source gives you. `lookup` makes the writer look up old values during commit and produce the missing change records itself. `full-compaction` generates the changelog from the difference between full compactions, which is the most general and the most expensive variant. With any of them enabled, the downstream job reads a table exactly like a topic: every update arrives, in order, without a queue in between.

# When to Choose Streamhouse

There is a trade-off space, and it is worth to place the architecture in it before adopting one.

{{ <resize_image path="streaming-lakehouse/images/streamhouse-when-to-choose.png" width={700} height={720} op="fit" /> }}
<p align="center">Fig.4 When to choose Streamhouse Architecture</p>

When the business value of a decision is high and the tolerance for delay is close to zero, a real time system with Flink on top of Kafka is still the right answer: the state lives in the streaming platform, the price of the cluster and of the operational work is the highest, and nothing else gives sub-second freshness.

When the value is still high but a few minutes of delay are acceptable, Streamhouse is the cheaper answer for the same data: Flink with Paimon tables, optionally with Flink CDC as the source, keeps one copy of the data which is at the same time the serving store, the history and the queue.

When the value per record is low and the reports are fine with hours of delay, the classic Lakehouse with Spark and Iceberg remains the simplest and the cheapest design, because it needs no always-on job at all.

The same tables and the same storage sit behind all three, which is why the choice is rarely permanent: a platform usually starts with the lakehouse, adds streamhouse tables where the freshness became valuable, and keeps Kafka only for the paths which truly need it. 


