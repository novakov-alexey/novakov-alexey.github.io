+++
title="Iceberg and Paimon as building blocks of Streaming Lakehouse"
date=2026-05-09


[extra]
category="blog"
toc = true

[taxonomies]
tags = ["big data", "flink", "paimon", "iceberg"]
categories = ["architecture"]
+++

This post will uncover relatively new Data Platform architectture called Streaming Lakehouse or Streamhouse for short.
We will look back at the history of Data Lakes, why they born and evolved into Lakehouses. Main part will be focusing on technologies for Streamhouse architecture such as Apache Flink and Paimon. Let's get started!

# Data Warehouse, Data Lake, Lakehouse, Streamhouse, any other house?

## Data Warehouse

Before the Big Data space was created, many companies kept their historical data in data warehouses. Data warehouse was usually a licensed database software like Oracle, SQL Server, Teradara and others. Although, these databases were mainly focusing to store transactional data, they could already support relatively big volumes to store and process. Soon, the internet companies like Yahoo realised that data warehouse efficiency was not enough to aggregate more data which they started to accumulate in early 2000s. People saw that they need to store terabytes of data daily and be able to process it on cheap comodity hardware.

## Data Lake

Eventually, Hadoop project was born. Hadoop came on scene with a couple of components such as Map-Reduce, HDFS, Hadoop-common and YARN. Most of the time when people say Hadoop they refer to all its components. Today, in 2026 we still see that the Hadoop project makes new releases, so that data teams can upgrade their already legacy environments. There is already a old trend to replace Hadoop installation with something like Lakehouse, which we describe later. Most existing data management frameworks, especially from Apache Foundation still support HDFS as one of the file system for data processing. Another example is  `hadoop-common` library, which is "leaked" to AWS S3 integration and that led to long-lasting dependency of Hadoop in already modern frameworks. It is really hard to get rid of Hadoop project dependencies in your data platform, if start to build one. However, many OSS projects in data management space already started to create new wave of libraries to detach themselves from Hadoop. For example, Paimon and Iceberg try to use S3 file system via their own s3/aws libraries.

A Data Lake architecture is an idea to process all kind of data wihtin one platform powered by Hadoop. Engineers could store structured, semi-structured and unstructured data in distributed file system. They were writing Map-Reduce jobs in Java language to read data in whatever format/structure it was stored on HDFS and to process it in parallel using Hadoop distributed workers. Computation results can be stored back to HDFS or elsewhere for sharing/reporting. Such approach inspired some people to call this architecture as Data Lake. Lake comes from idea that engineers could store data in any shape and define schema when reading it, i.e. they could work with data without those typical constraints that traditional databases and data warehouse implied. 

## Lakehouse and Table Formats

Although Data Lakes was a conscious step towards "Not Only SQL" paradigm, people quickly realised that they are missing those useful tools from RDMS world like SQL, tables, database schemas, indicies, table statistics, changes as committs to metadata layer, ACID transactions, time traveling and data rollbacks. Then on the scene came several table formats, preliminary in the same time. They are:

- Apache HUDI
- Delta Lake
- Apache Iceberg

- and much later we got Apache Paimon. 

All of the table formats support Parquet and ORC, some also support Avro as file formats where actual data will be eventually stored. Although, Apache Hive was already pretending to make a Data Lake as a Data Warehouse for Big Data, it does not have those imporatant features to transition to what we call today as Lakehouse.  Transactional and metadata layers in a form of table format was a missing piece in the Data Lake to move forward.

First three were mainly driven by big data processing framework like Apache Spark. However, Paimon was first introduced under a name __Flink Table Store__ and it was a part of the Apache Flink project. Now Paimon is an indepdendant project which supports Flink, Spark and few other data processing engines. However, its main rerference engine stays Apache Flink.

Why Table Formats were so important to invent for the Lakehouse transition?

Answer is to cover those missing functionality which is available `out-of-the-box` in most RDBMs like PostgreSQL. A table format consists of an SDK, which processing engines and programming languages use to work with table metadata and data itself. Also, it creates table metadata, usually these are separate folders on stored close to the main data files like Parquet. 

Table Fomat SDK together with storage client library act like a `thick` client which "know" about its table data a lot more than just table schema. User's code or code within the processing engine like Spark can just use table format SDK to concurrently write and read data from the file system, build efficient execution plan based on the available metadata of the table in runtime. All this works without a server part. Every table client follows the rules in the code of SDKs which they import in their runtimes. 

The most prominent and anticipted features of table formats are:

- ACID transactions: they allow to fail or succeed, no more partial success or failure when writing or reading data. 
- Concurrency: optimistic concurrency algroithm allows to use multiple client in the same time to read and write data to the same table
- Update and Delete rows: this was a pain in the plain Hive table to just purge something or update. The only viable way was to use table partitions and overwrite them completely with new data to update or remove few rows
- Merge-on-Read or Copy-on-Write modes: allows to select what needs to work faster read or write side when working with particular table
- Indexing, clustering, various filters to efficiently query data from the underlying Parquet or ORC data files. This feature allows to return result for some anyltical queires just working with metadata layer skipping completely data files reading step. Although, we also have quite a lot of helpful metadata in the Parquet and ORC footers as well. Table format metadata speeds up reading and writing data to the file system by an order of magnitude. 
- Table versioning, rollbacks or time traveling. This all ecopases the same base feature of making changes to the table by using metadata layer first. When 
we write or delete data from the table, physical data files remain there until special snapshot expiration process takes place. This allows us to rollback table state to specific historical data time or commit it, usually called snapshot id. 


